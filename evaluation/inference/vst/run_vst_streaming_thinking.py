#!/usr/bin/env python3
"""Question-independent VST streaming thoughts, FIFO memory and causal ASR.

Official mechanism: VST-RL/recurrent/impls/video_memory.py (type1) and the VST
paper (arXiv 2603.12262), sections 2.1/A. Thoughts are generated on completed
clips before the current question is exposed. The evidence is adapted to the
joint 4096-token budget of the benchmark, which is smaller than the budget used
in the VST paper.
"""
import argparse
import fcntl
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import sys
import threading
import time

from vst_streaming_policy import (Budget, fifo, pending_clips,
    visual_frames, evidence_tokens, extract_answer, bounded_asr, answer_token_time, query_clock)

SCRIPT_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = Path(os.environ.get('STREAMMT_PACKAGE_ROOT', SCRIPT_DIR.parents[2]))
IMPLEMENTATION_REVISION = 'asr_roundtrip_final_content'


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False) + '\n')
    tmp.replace(path)


def append(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + '\n')
        handle.flush()


def records(path):
    if not path.exists(): return []
    rows = []
    with path.open('rb') as handle:
        offset = 0
        for line in handle:
            if not line.strip(): offset += len(line); continue
            try: row = json.loads(line)
            except (ValueError, UnicodeError):
                if line.endswith(b'\n') or handle.read(1): raise
                backup = path.with_name(path.name + '.partial_tail_' + str(time.time_ns()))
                shutil.copy2(path, backup)
                with path.open('r+b') as out: out.truncate(offset)
                print('Recovered interrupted final append; backup=', backup, flush=True)
                break
            rows.append(row); offset += len(line)
        else:
            if offset and not line.endswith(b'\n'):
                with path.open('ab') as out: out.write(b'\n')
    return rows


def base_module():
    p = SCRIPT_DIR / 'run_vst_multiturn_batch_asr_fair.py'
    spec = importlib.util.spec_from_file_location('vst_original_adapter', p)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def options():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--limit', type=int)
    p.add_argument('--budget', type=int, default=4096)
    p.add_argument('--thought-memory-tokens', type=int, default=1024)
    p.add_argument('--asr-max-tokens', type=int, default=384)
    p.add_argument('--thought-max-new-tokens', type=int, default=256)
    p.add_argument('--max-new-tokens', type=int, default=2048)
    p.add_argument('--fps', type=float, default=2.0)
    p.add_argument('--model-path', default='Catalan258/VST-7B')
    p.add_argument('--video-root', type=Path, default=PACKAGE_ROOT/'videos')
    p.add_argument('--video-map', type=Path, default=PACKAGE_ROOT/'work/video_map.json')
    p.add_argument('--precomputed-asr-dir', type=Path, default=PACKAGE_ROOT/'work/asr')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--disable-flash-attn', action='store_true')
    return p.parse_args()


def generate(model, processor, vision, messages, args, extra_tokens, max_new, *, final_answer=False):
    import torch
    from transformers import TextIteratorStreamer
    prepared = time.perf_counter()
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, videos = vision(messages)
    inputs = processor(text=[text], images=images, videos=videos, padding=True, return_tensors='pt')
    inputs = {k:v.to(args.device) if hasattr(v, 'to') else v for k,v in inputs.items()}
    tokenizer = processor.tokenizer
    vid = tokenizer.convert_tokens_to_ids('<|video_pad|>')
    visual = int((inputs['input_ids'] == vid).sum().item())
    actual = evidence_tokens(visual, extra_tokens[0], extra_tokens[1], args.budget)
    timing = dict(input_token_count=int(inputs['input_ids'].shape[1]), visual_input_tokens=visual,
                  asr_input_tokens=extra_tokens[0], thought_memory_input_tokens=extra_tokens[1],
                  evidence_input_tokens=actual, prepare_sec=time.perf_counter()-prepared,
                  max_new_tokens=max_new, num_generated_tokens=0)
    token_ids, arrivals = [], []
    start = time.perf_counter()
    class TimedStreamer(TextIteratorStreamer):
        def put(self, value):
            if not self.next_tokens_are_prompt and value.numel():
                arrived = time.perf_counter()-start
                if timing.get('first_token_sec') is None:
                    timing['first_token_sec'] = arrived
                timing['num_generated_tokens'] += int(value.numel())
                if final_answer:
                    ids = value.reshape(-1).tolist()
                    token_ids.extend(ids); arrivals.extend([arrived]*len(ids))
            super().put(value)
    streamer = TimedStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=600)
    errors = []
    def run():
        try:
            with torch.inference_mode():
                model.generate(**inputs, max_new_tokens=max_new, do_sample=False, streamer=streamer)
        except BaseException as error:
            errors.append(error)
            streamer.on_finalized_text('', stream_end=True)
    thread = threading.Thread(target=run, daemon=True); thread.start()
    chunks = []
    for chunk in streamer: chunks.append(chunk)
    thread.join()
    if errors: raise errors[0]
    timing['full_generate_sec'] = time.perf_counter()-start
    timing['first_token_sec'] = timing.get('first_token_sec')
    timing['streaming_first_token_enabled'] = True
    timing['wall_sec'] = time.perf_counter()-prepared
    answer = ''.join(chunks).strip()
    timing['first_generated_token_sec'] = timing['first_token_sec']
    if final_answer:
        first, index = answer_token_time(tokenizer, token_ids, arrivals)
        timing.update(first_answer_content_sec=first, first_answer_content_token_index=index,
                      answer_token_boundary='first_final_answer_content_excluding_think_and_box_wrapper')
    del inputs, images, videos
    return answer, timing


def causal_asr(base, video, video_id, end, args, tokenizer, max_tokens):
    # Ask the existing causal selector for untruncated text, then apply the
    # budget on a source-text suffix. Do NOT decode a sliced BPE token stream.
    text, debug = base.visible_asr_context(video_path=video, video_id=video_id,
        current_time=end, asr_dir=args.precomputed_asr_dir, tokenizer=tokenizer, max_tokens=0)
    text, count = bounded_asr(text, tokenizer, max_tokens)
    debug.update(max_context_tokens=max_tokens, used_tokens=count, used_chars=len(text),
                 truncated=debug.get('raw_tokens', 0)>count,
                 truncation_policy='unicode_source_suffix_final_encode_bounded')
    return text, debug, count


def messages(memory, video, sampling, asr, question=None, context=''):
    # The streaming phase receives neither the question nor its GT.
    system = 'You are a Streaming Video Analyst.'
    if memory: system += '\n' + memory
    content = []
    start, end = sampling['video_start'], sampling['video_end']
    content.append(dict(type='text', text=f'Time={start:.3f}-{end:.3f}s'))
    if sampling['nframes']:
        content.append(dict(type='video', video=str(video), video_start=start, video_end=end,
                            nframes=sampling['nframes'], resized_height=sampling['height'],
                            resized_width=sampling['width'], min_pixels=100*28*28))
    if asr: content.append(dict(type='text', text='Causal speech transcript:\n'+asr))
    if question is not None:
        query = f'Time={end:.3f}s\nUse the video memory and current clip to answer the problem.\n'
        if context: query += 'Relevant previous dialogue context:\n'+context+'\n'
        query += question + '\nReturn a concise final answer in \\boxed{}.'
        content.append(dict(type='text', text=query))
    return [dict(role='system', content=[dict(type='text',text=system)]), dict(role='user',content=content)]


def fingerprint(row, video, args):
    body = dict(implementation_revision=IMPLEMENTATION_REVISION,
                row=row, video=str(video), video_stat=[video.stat().st_size, video.stat().st_mtime_ns],
                config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()
                        if k not in ('dataset','output_dir','limit','resume','device')})
    return hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()


def dialogue(row, video, model, processor, vision, args, base):
    from qwen_vl_utils.vision_process import smart_resize
    tok = processor.tokenizer
    budget = Budget(args.budget,args.thought_memory_tokens,args.asr_max_tokens,120,args.fps,args.thought_max_new_tokens)
    budget.validate()
    fps, count, duration, width, height = base.video_metadata(video)
    if not width or not height: raise ValueError('Missing video dimensions')
    rh, rw = smart_resize(height,width,factor=28,min_pixels=100*28*28,max_pixels=105*28*28)
    pair_tokens = rh*rw//(28*28)
    chunk_sec = budget.clip_seconds(pair_tokens)
    signature = fingerprint(row,video,args)
    key = hashlib.sha256(str(row['id']).encode()).hexdigest()[:24]
    checkpoint = args.output_dir/'checkpoints'/(key+'.json')
    state = dict(signature=signature, entries=[], processed_end=0.0, virtual_ready=0.0, last_answer_complete=0.0,
                 turns=[], physical_compute=0.0)
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text()); assert state['signature']==signature,'Checkpoint identity changed'
    questions = row['dialogue']
    assert len(state['turns']) <= len(questions)
    history = [(t['question'],t['prediction']) for t in state['turns']]
    for turn in questions[len(state['turns']):]:
        query_time = base.coerce_time(turn.get('timestamp'))
        if query_time is None or query_time < 0: raise ValueError('Invalid question timestamp')
        if duration is not None: query_time = min(query_time,duration)
        begin = time.perf_counter(); thought_sec=0.0; thought_video_sec=0.0; new_thoughts=0; observed_tokens=0
        interval = max(0,query_time-(state['turns'][-1]['timestamp'] if state['turns'] else 0))
        for start,end in pending_clips(state['processed_end'],query_time,chunk_sec):
            entries, memory, mt = fifo(state['entries'],tok,budget.thought)
            astart=time.perf_counter()
            asr, debug, at=causal_asr(base,video,row['video_id'],end,args,tok,budget.asr)
            capacity,_=budget.frames(pair_tokens,mt,at)
            sampling=dict(video_start=start,video_end=end,nframes=visual_frames(start,end,fps,capacity,args.fps),height=rh,width=rw)
            raw,timing=generate(model,processor,vision,messages(memory,video,sampling,asr),args,(at,mt),budget.thought_new_tokens)
            cost=time.perf_counter()-astart
            entry=dict(start=start,end=end,text=raw)
            if raw: entries.append(entry)
            state['entries'],_,_=fifo(entries,tok,budget.thought)
            state['processed_end']=end
            state['virtual_ready']=max(float(state['virtual_ready']),end,state['last_answer_complete'])+cost
            state['physical_compute']+=cost
            append(args.output_dir/'thought_traces'/(key+'.jsonl'),dict(dataset_id=row['id'],
                start=start,end=end,raw_thought=raw,question_conditioned=False,timing=timing,asr_debug=debug))
            atomic(checkpoint,state)
            thought_sec+=cost;thought_video_sec+=timing['prepare_sec'];new_thoughts+=1;observed_tokens+=timing['visual_input_tokens']
            print(json.dumps(dict(event='THOUGHT',dataset_id=row['id'],end=end,evidence_tokens=timing['evidence_input_tokens'],memory_tokens=mt)),flush=True)
        state['entries'],memory,mt=fifo(state['entries'],tok,budget.thought)
        astart=time.perf_counter()
        asr,asr_debug,at=causal_asr(base,video,row['video_id'],query_time,args,tok,budget.asr)
        asr_sec=time.perf_counter()-astart
        capacity,visual_budget=budget.frames(pair_tokens,mt,at)
        # The native short-term visual FIFO retains the latest full capacity,
        # not just a tiny remainder after the last thinking boundary. Its
        # duration and frame count are derived from the remaining joint budget.
        visual_start=max(0.0,query_time-capacity/args.fps)
        sampling=dict(video_start=visual_start,video_end=query_time,
            nframes=visual_frames(visual_start,query_time,fps,capacity,args.fps),height=rh,width=rw)
        cmstart=time.perf_counter(); context=''; cmdebug=None
        if history:
            context,cmdebug=base.manage_dialogue_context_vst(model=model,processor=processor,
                dialogue_history_text=base.format_direct_dialogue_history(history),question=turn['q'],
                device=args.device,max_new_tokens=512,max_chars=1200)
        ctx_sec=time.perf_counter()-cmstart if history else 0.0
        raw,timing=generate(model,processor,vision,messages(memory,video,sampling,asr,turn['q'],context),
                            args,(at,mt),args.max_new_tokens,final_answer=True)
        answer=extract_answer(raw)
        arrival,residual=query_clock(query_time,state['last_answer_complete'],state['virtual_ready'])
        before=residual+asr_sec+ctx_sec+timing['prepare_sec']
        online=before+timing['full_generate_sec']
        first=timing['first_answer_content_sec']
        output=dict(turn=turn.get('turn'),timestamp=float(turn['timestamp']),question=turn['q'],reference_answer=turn['a'],
            prediction=answer,raw_prediction=raw,prediction_cleaned=answer!=raw,dialogue_context_mode='self',
            dialogue_context_manager='selective',dialogue_context_manager_debug=cmdebug,
            context_management_sec=ctx_sec,asr_load_sec=asr_sec,asr_available=bool(asr_debug.get('available')),
            asr_context=asr,asr_debug=asr_debug,asr_context_tokens=at,asr_max_context_tokens=budget.asr,
            total_evidence_token_budget=budget.total,thought_memory_tokens=mt,thought_memory_cap=budget.thought,
            thought_memory=memory,visual_token_budget=visual_budget,visible_visual_frames=sampling['nframes'],
            actual_visual_input_tokens=timing['visual_input_tokens'],actual_evidence_input_tokens=timing['evidence_input_tokens'],
            evidence_budget_sum=timing['evidence_input_tokens'],answer_input_memory_tokens=timing['evidence_input_tokens'],
            answer_input_total_context_tokens=timing['input_token_count'],segment_start=sampling['video_start'],segment_end=query_time,
            answer_generation_sec=timing['full_generate_sec'],answer_full_generate_sec=timing['full_generate_sec'],
            answer_first_token_sec=first,answer_generation_timing=timing,
            answer_first_generated_token_sec=timing['first_generated_token_sec'],
            rpd_endpoint='first_final_answer_content_token_not_background_thought',
            rpd_measurement_kind='causal_virtual_clock_estimate_with_measured_services',
            inference_before_answer_sec=timing['prepare_sec'],inference_response_sec=asr_sec+ctx_sec+timing['wall_sec'],
            online_response_sec=online,online_response_parallel_sec=online,
            online_rpd_first_token_sec=before+first if first is not None else None,
            online_rpd_background_wait_sec=residual+asr_sec+ctx_sec,
            serial_first_token_rpd_sec=thought_sec+asr_sec+ctx_sec+timing['prepare_sec']+first if first is not None else None,
            video_processing_sec=thought_video_sec+timing['prepare_sec'],memory_update_sec=max(0,thought_sec-thought_video_sec),
            pre_question_compute_sec=thought_sec,stream_interval_sec=interval,
            stream_hidden_precompute_sec=max(0,thought_sec-residual),stream_residual_precompute_sec=residual,
            stream_residual_parallel_memory_update_sec=residual,
            virtual_query_arrival_sec=arrival,virtual_thought_ready_sec=state['virtual_ready'],
            streaming_thought_count=new_thoughts,streaming_thought_compute_sec=thought_sec,
            streaming_thought_visual_tokens_processed=observed_tokens,streaming_thought_query_independent=True,
            timing_model='causal_clip_release_serial_background_virtual_clock',
            worker_layout_phase=os.environ.get('VST_LAYOUT_PHASE','unknown'),
            answer_visual_window_policy='recent_native_visual_fifo_budgeted_2fps',
            context_manager_budget_is_additional=True,
            elapsed_sec=time.perf_counter()-begin)
        state['last_answer_complete']=arrival+online
        state['turns'].append(output);history.append((turn['q'],answer));atomic(checkpoint,state)
        print(json.dumps(dict(event='ANSWER',dataset_id=row['id'],turn=turn.get('turn'),nonempty=bool(answer),
              evidence_tokens=timing['evidence_input_tokens'],new_thoughts=new_thoughts,first_token_sec=first)),flush=True)
    return dict(dataset_id=row['id'],id=row['id'],video_id=row['video_id'],video_path=str(video),
        turns=state['turns'],num_turns=len(state['turns']),dialogue_elapsed_sec=state['physical_compute']+
        sum(t['inference_response_sec'] for t in state['turns']),streaming_policy='vst_question_independent_streaming_thinking_shared4096',
        model_family='vst7b_qwen2_5_vl',audio_mode='asr',dialogue_context_mode='self',dialogue_context_manager='selective',
        budget_policy='visual_plus_causal_asr_plus_fifo_thoughts_le_4096_ctxmgr_extra',source_signature=signature)


def main():
    args=options();args.output_dir.mkdir(parents=True,exist_ok=True)
    budget=Budget(args.budget,args.thought_memory_tokens,args.asr_max_tokens,120,args.fps,args.thought_max_new_tokens);budget.validate()
    data=json.loads(args.dataset.read_text());assert len({r['id'] for r in data})==len(data)
    base=base_module();video_map=base.normalize_video_map(args.video_map,args.video_root)
    result_path=args.output_dir/'predictions.jsonl';saved=records(result_path) if args.resume else []
    done={r['dataset_id'] for r in saved};assert len(done)==len(saved),'Duplicate saved dialogues'
    assert done <= {r['id'] for r in data}
    pending=[r for r in data if r['id'] not in done]
    if args.limit is not None:pending=pending[:args.limit]
    atomic(args.output_dir/'run_config.json',dict(args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        mechanism='VST type1 clip thoughts + FIFO memory; question independent',budget_policy='visual+ASR+thought<=4096; ctxmgr extra',
        initial_completed=len(done)))
    if not pending:atomic(args.output_dir/'status.json',dict(state='complete',rows=len(done)));return
    vision=base.setup_vst_imports(args.budget,120,100*28*28)
    args.hf_local_files_only=os.environ.get('HF_HUB_OFFLINE')=='1'
    # Host-local lock so that concurrent workers do not load checkpoints at the same time.
    with (Path(tempfile.gettempdir())/'streammt_model_load.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        model,processor=base.load_model(args)
    atomic(args.output_dir/'ready.json',dict(pid=os.getpid(),model=args.model_path))
    for row in pending:
        video=base.resolve_video_path(row['video_id'],video_map,{},args.video_root)
        if video is None:raise FileNotFoundError(row['video_id'])
        result=dialogue(row,video,model,processor,vision,args,base)
        assert len(result['turns'])==len(row['dialogue'])
        append(result_path,result);done.add(row['id'])
        atomic(args.output_dir/'status.json',dict(state='running',rows=len(done),last_id=row['id']))
        gc.collect()
    atomic(args.output_dir/'status.json',dict(state='complete',rows=len(done)))


if __name__=='__main__':main()
