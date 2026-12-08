import math
import os
import argparse
import json
import inspect
import torchaudio
import numpy as np
import random

from tqdm import tqdm
from llava.eval.model_utils import load_video
from decord import VideoReader, cpu

from longva.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from longva.conversation import conv_templates, SeparatorStyle
from longva.model.builder import load_pretrained_model
# from llavanext.model.builder import load_pretrained_model  as load_llava_next 
from longva.utils import disable_torch_init
from longva.mm_utils import tokenizer_image_token, process_images, get_model_name_from_path
from utiles import compute_gradients, Optical_flow, SSIM, long_short_memory_update, \
                    long_short_memory_update_with_summarize, search_tree, search_tree_multi_modal, \
                    fast_search_tree_multi_modal_with_embedding, MultimodalTreeNode, TreeNode, build_prompt_with_search_memory_only_related, \
                    fast_search_tree_multi_modal_with_feature_embedding, \
                    convert_to_markdown, visualize_memory_feature_with_PCA, \
                    calculate_forgetting_probabilities, select_data_without_replacement, compress_spatial_features, weighted_kmeans_feature, \
                    fast_building_memory_tree_summarize_token, count_nodes_by_depth, RED, RESET, BLUE, GREEN# from llama_index.legacy.llms import (HuggingFaceLLM, CustomLLM, CompletionResponse, CompletionResponseGen, LLMMetadata)
# from llama_index.core.llms.callbacks import llm_completion_callback
from utiles import process_images as process_images_ours
from typing import Optional, List, Mapping, Any, Tuple, Dict
from memory_bank.memory_retrieval.local_doc_qa import LocalMemoryRetrieval
from memory_bank.memory_utils import summarize_memory_event_personality, enter_name, save_local_memory
from memory_bank.summarize_memory import LLMClientLLaMA3
# from transformers import EvalPrediction, Trainer
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, AutoModel
from memory_bank.prompt_utils import *

import torch.nn.functional as F

from PIL import Image
import math
import torch


def _tail_text(text, max_chars):
    text = str(text or "").strip()
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return "... " + text[-max_chars:]


def _as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _audio_text_for_span(audio_info, start_t, end_t, max_chars):
    texts = []
    for segment in audio_info.get("segments", []) or []:
        if not isinstance(segment, dict):
            continue
        seg_start = _as_float(segment.get("start"))
        seg_end = _as_float(segment.get("end"))
        text = str(segment.get("text") or "").strip()
        if seg_start is None or seg_end is None or not text:
            continue
        if seg_end <= start_t or seg_start >= end_t:
            continue
        texts.append(text)
    return _tail_text(" ".join(texts).strip(), max_chars)


def _refine_audio_text_by_kmeans_labels(audio_info, labels, num_centroids):
    if not isinstance(audio_info, dict) or labels is None:
        return audio_info
    feature_times = [_as_float(value) for value in audio_info.get("feature_times", [])]
    if not feature_times:
        return audio_info

    labels_list = labels.detach().cpu().tolist() if hasattr(labels, "detach") else list(labels)
    usable = min(len(feature_times), len(labels_list))
    if usable <= 0:
        return audio_info
    feature_times = feature_times[:usable]
    labels_list = labels_list[:usable]

    sorted_times = sorted(t for t in feature_times if t is not None)
    if len(sorted_times) >= 2:
        deltas = [b - a for a, b in zip(sorted_times, sorted_times[1:]) if b > a]
        half_stride = float(np.median(deltas)) / 2 if deltas else 0.25
    else:
        half_stride = 0.25

    bucket_start = _as_float(audio_info.get("start"))
    bucket_end = _as_float(audio_info.get("end"))
    max_chars = int(audio_info.get("max_chars", 1200) or 1200)
    per_centroid_chars = max(120, max_chars // max(1, int(num_centroids)))

    lines = []
    for centroid_idx in range(int(num_centroids)):
        times = [
            feature_times[idx]
            for idx, label in enumerate(labels_list)
            if int(label) == centroid_idx and feature_times[idx] is not None
        ]
        if not times:
            continue
        start_t = min(times) - half_stride
        end_t = max(times) + half_stride
        if bucket_start is not None:
            start_t = max(bucket_start, start_t)
        if bucket_end is not None:
            end_t = min(bucket_end, end_t)
        if end_t <= start_t:
            end_t = start_t + max(0.01, half_stride)
        text = _audio_text_for_span(audio_info, start_t, end_t, per_centroid_chars)
        if not text:
            continue
        lines.append(f"- centroid {centroid_idx} [{start_t:.2f}s-{end_t:.2f}s]: {text}")

    if not lines:
        return audio_info
    refined = dict(audio_info)
    refined["centroid_audio_text"] = "\n".join(lines)
    refined["centroid_audio_alignment"] = True
    return refined
import time
import cv2
import threading
import queue
import time
import gc


def _supports_mm_start_end(model, backend_adapter=None):
    if backend_adapter is not None:
        return backend_adapter.supports_mm_start_end(model)
    return bool(getattr(model.config, "mm_use_im_start_end", False))


def _prompt_image_token(backend_adapter=None):
    if backend_adapter is not None:
        return backend_adapter.get_prompt_image_token()
    return DEFAULT_IMAGE_TOKEN


def _generation_device(model):
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        try:
            return next(model.parameters()).device
        except Exception:
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _call_backend_generate_answer(
    backend_adapter,
    prompt,
    model,
    tokenizer,
    image_embeddings,
    *,
    temperature,
    top_p,
    num_beams,
    max_new_tokens,
    generation_timing=None,
):
    kwargs = {
        "temperature": temperature,
        "top_p": top_p,
        "num_beams": num_beams,
        "max_new_tokens": max_new_tokens,
    }
    if generation_timing is not None:
        try:
            params = inspect.signature(backend_adapter.generate_answer).parameters
        except (TypeError, ValueError):
            params = {}
        if "generation_timing" in params:
            kwargs["generation_timing"] = generation_timing
    return backend_adapter.generate_answer(
        prompt,
        model,
        tokenizer,
        image_embeddings,
        **kwargs,
    )


def _mean_optical_flow_magnitude(last_frame_rgb, current_frame_rgb):
    if last_frame_rgb is None or current_frame_rgb is None:
        return 0.0
    last_gray = cv2.cvtColor(last_frame_rgb, cv2.COLOR_RGB2GRAY)
    current_gray = cv2.cvtColor(current_frame_rgb, cv2.COLOR_RGB2GRAY)
    max_side = max(last_gray.shape[:2])
    if max_side > 224:
        scale = 224.0 / float(max_side)
        size = (max(1, int(last_gray.shape[1] * scale)), max(1, int(last_gray.shape[0] * scale)))
        last_gray = cv2.resize(last_gray, size, interpolation=cv2.INTER_AREA)
        current_gray = cv2.resize(current_gray, size, interpolation=cv2.INTER_AREA)
    flow = cv2.calcOpticalFlowFarneback(
        last_gray,
        current_gray,
        None,
        0.5,
        3,
        15,
        2,
        5,
        1.2,
        0,
    )
    magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    return float(np.mean(magnitude))


MEMORY_MODALITY_SPANS_ATTR = "_streamchat_memory_modality_spans"


def memory_token_length(feature):
    if feature is None or not hasattr(feature, "shape") or feature.ndim == 0:
        return 0
    return int(feature.reshape(-1, feature.shape[-1]).shape[0])


def set_memory_modality_spans(feature, spans):
    normalized = []
    for span in spans or []:
        length = int(span.get("length", 0) or 0)
        if length > 0:
            normalized.append({"modality": str(span.get("modality", "video")), "length": length})
    try:
        setattr(feature, MEMORY_MODALITY_SPANS_ATTR, normalized)
    except Exception:
        pass
    return feature


def get_memory_modality_spans(feature, fallback_modality="video"):
    spans = getattr(feature, MEMORY_MODALITY_SPANS_ATTR, None)
    if spans:
        return [{"modality": str(span["modality"]), "length": int(span["length"])} for span in spans]
    length = memory_token_length(feature)
    if length <= 0:
        return []
    return [{"modality": fallback_modality, "length": length}]


def merge_memory_modality_spans(features, fallback_modality="video"):
    merged = []
    for feature in features:
        for span in get_memory_modality_spans(feature, fallback_modality=fallback_modality):
            if merged and merged[-1]["modality"] == span["modality"]:
                merged[-1]["length"] += int(span["length"])
            else:
                merged.append({"modality": span["modality"], "length": int(span["length"])})
    return merged


def attach_merged_memory_spans(feature, sources, fallback_modality="video"):
    return set_memory_modality_spans(
        feature,
        merge_memory_modality_spans(sources, fallback_modality=fallback_modality),
    )


def compress_memory_modality_spans(spans, target_len, fallback_modality="video"):
    target_len = int(target_len or 0)
    if target_len <= 0:
        return []
    labels = []
    for span in spans or []:
        modality = str(span.get("modality", fallback_modality) or fallback_modality)
        length = int(span.get("length", 0) or 0)
        if length > 0:
            labels.extend([modality] * length)
    if not labels:
        return [{"modality": fallback_modality, "length": target_len}]
    if len(labels) <= target_len:
        labels.extend([labels[-1]] * (target_len - len(labels)))
        compressed_labels = labels[:target_len]
    else:
        compressed_labels = []
        for index_chunk in torch.chunk(torch.arange(len(labels)), target_len, dim=0):
            counts = {}
            for label_index in index_chunk.tolist():
                label = labels[int(label_index)]
                counts[label] = counts.get(label, 0) + 1
            compressed_labels.append(max(counts.items(), key=lambda item: item[1])[0])

    compressed = []
    for label in compressed_labels:
        if compressed and compressed[-1]["modality"] == label:
            compressed[-1]["length"] += 1
        else:
            compressed.append({"modality": label, "length": 1})
    return compressed


def _slice_modality_spans(spans, start, end, target_len, fallback_modality="video"):
    target_len = int(target_len or 0)
    if target_len <= 0:
        return []
    sliced = []
    cursor = 0
    for span in spans or []:
        length = int(span.get("length", 0) or 0)
        if length <= 0:
            continue
        span_start = cursor
        span_end = cursor + length
        overlap_start = max(int(start), span_start)
        overlap_end = min(int(end), span_end)
        if overlap_end > overlap_start:
            modality = str(span.get("modality", fallback_modality) or fallback_modality)
            overlap_len = overlap_end - overlap_start
            if sliced and sliced[-1]["modality"] == modality:
                sliced[-1]["length"] += overlap_len
            else:
                sliced.append({"modality": modality, "length": overlap_len})
        cursor = span_end
    sliced_len = sum(int(span["length"]) for span in sliced)
    if sliced_len == target_len:
        return sliced
    return compress_memory_modality_spans(sliced, target_len, fallback_modality=fallback_modality)


def _slice_memory_embeddings(embeddings, spans, max_tokens, keep="tail"):
    if embeddings is None:
        return None, []
    total_tokens = int(embeddings.shape[0])
    max_tokens = max(0, int(max_tokens or 0))
    if total_tokens <= max_tokens:
        return embeddings, list(spans or [])
    if max_tokens <= 0:
        return embeddings[:0], []
    if keep == "tail":
        start = total_tokens - max_tokens
        end = total_tokens
    else:
        start = 0
        end = max_tokens
    return (
        embeddings[start:end],
        _slice_modality_spans(spans, start, end, max_tokens),
    )


def _prompt_token_count(tokenizer, prompt):
    try:
        encoded = tokenizer(prompt)
        input_ids = getattr(encoded, "input_ids", None)
        if input_ids is None and isinstance(encoded, Mapping):
            input_ids = encoded.get("input_ids")
        if input_ids is not None:
            return int(len(input_ids))
    except Exception:
        return None
    return None


def apply_fair_memory_block_budget(
    short_memory_embedding,
    short_memory_modalities,
    long_memory_embeddings,
    long_memory_modalities,
    tokenizer,
    prompt,
    answer_timing=None,
):
    target_total = int(os.environ.get("STREAMCHAT_FAIR_CONTEXT_TARGET_TOKENS", "0") or "0")
    block_tokens = int(os.environ.get("STREAMCHAT_FAIR_MEMORY_BLOCK_TOKENS", "0") or "0")
    if target_total <= 0 or block_tokens <= 0:
        parts = [short_memory_embedding]
        modalities = list(short_memory_modalities or [])
        if long_memory_embeddings is not None:
            parts.append(long_memory_embeddings)
            modalities.extend(long_memory_modalities or [])
        return torch.cat(parts, dim=0), modalities

    text_tokens = _prompt_token_count(tokenizer, prompt)
    if text_tokens is None:
        text_tokens = 0
    available = max(0, int(target_total) - int(text_tokens))
    total_block_budget = max(0, available // int(block_tokens))
    max_total_blocks = int(os.environ.get("STREAMCHAT_FAIR_MEMORY_MAX_BLOCKS", "0") or "0")
    if max_total_blocks > 0:
        total_block_budget = min(total_block_budget, max_total_blocks)

    short_block_cap = int(os.environ.get("STREAMCHAT_FAIR_SHORT_MEMORY_MAX_BLOCKS", "0") or "0")
    long_block_cap = int(os.environ.get("STREAMCHAT_FAIR_LONG_MEMORY_MAX_BLOCKS", "0") or "0")
    short_before = int(short_memory_embedding.shape[0]) if short_memory_embedding is not None else 0
    long_before = int(long_memory_embeddings.shape[0]) if long_memory_embeddings is not None else 0
    short_budget_blocks = total_block_budget
    if short_block_cap > 0:
        short_budget_blocks = min(short_budget_blocks, short_block_cap)
    short_budget_tokens = short_budget_blocks * int(block_tokens)
    short_limited, short_modalities_limited = _slice_memory_embeddings(
        short_memory_embedding,
        short_memory_modalities,
        short_budget_tokens,
        keep="tail",
    )
    short_after = int(short_limited.shape[0]) if short_limited is not None else 0

    remaining_blocks = max(0, total_block_budget - math.ceil(short_after / int(block_tokens)))
    if long_block_cap > 0:
        remaining_blocks = min(remaining_blocks, long_block_cap)
    long_budget_tokens = remaining_blocks * int(block_tokens)
    long_limited, long_modalities_limited = _slice_memory_embeddings(
        long_memory_embeddings,
        long_memory_modalities,
        long_budget_tokens,
        keep="head",
    )
    long_after = int(long_limited.shape[0]) if long_limited is not None else 0

    parts = []
    modalities = []
    if short_limited is not None and short_after > 0:
        parts.append(short_limited)
        modalities.extend(short_modalities_limited or [])
    if long_limited is not None and long_after > 0:
        parts.append(long_limited)
        modalities.extend(long_modalities_limited or [])
    if not parts:
        parts.append(short_memory_embedding[:0])
        modalities = []
    image_embeddings = torch.cat(parts, dim=0)
    if answer_timing is not None:
        answer_timing["fair_context_target_tokens"] = float(target_total)
        answer_timing["fair_context_block_tokens"] = float(block_tokens)
        answer_timing["fair_context_prompt_text_tokens_estimate"] = float(text_tokens)
        answer_timing["fair_context_available_memory_tokens"] = float(available)
        answer_timing["fair_context_total_block_budget"] = float(total_block_budget)
        answer_timing["fair_context_short_memory_tokens_before"] = float(short_before)
        answer_timing["fair_context_short_memory_tokens_after"] = float(short_after)
        answer_timing["fair_context_long_memory_tokens_before"] = float(long_before)
        answer_timing["fair_context_long_memory_tokens_after"] = float(long_after)
        answer_timing["fair_context_memory_tokens_before"] = float(short_before + long_before)
        answer_timing["fair_context_memory_tokens_after"] = float(short_after + long_after)
    if short_before + long_before != int(image_embeddings.shape[0]):
        print(
            "[fair_context][memory_blocks] "
            f"target_total={target_total} text_tokens={text_tokens} "
            f"block_tokens={block_tokens} blocks={total_block_budget} "
            f"short={short_before}->{short_after} long={long_before}->{long_after} "
            f"memory={short_before + long_before}->{int(image_embeddings.shape[0])}"
        )
    return image_embeddings, modalities

    
def parse_args():
    """
    Parse command-line arguments.
    """
    parser = argparse.ArgumentParser()

    # Define the command-line arguments
    parser.add_argument('--video_dir', help='Directory containing video files.', required=True)
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--conv-mode", type=str, required=False, default='video-chatgpt_v1')
    parser.add_argument("--mode", type=str, required=False, default='off_line')
    # settongs for memory structure
    parser.add_argument("--chunk_size", type=int, default=20)
    parser.add_argument("--num_clusters", type=int, default=5)
    parser.add_argument("--interval", type=int, default=10)
    parser.add_argument("--short_window", type=int, default=20)
    parser.add_argument("--remember_window", type=int, default=5)
    parser.add_argument("--tau", type=int, default=5)
    parser.add_argument("--compress_rate", type=int, default=1)
    # settings for other part
    parser.add_argument("--num_chunks", type=int, default=1)
    parser.add_argument("--chunk_idx", type=int, default=0)
    parser.add_argument("--num_frames", type=int, default=4)
    parser.add_argument("--device", type=str, required=False, default='cuda:0')
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--sample_rate", type=float, default=0.5)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--memory_basic_dir", type=str, required=True, default='/Ours/memory_bank/memories')
    parser.add_argument("--memory_file", type=str, required=False, default='updata_memories_for_streaming.json')
    parser.add_argument("--save_file", type=str, required=True, default='result_for_streaming.json')
    parser.add_argument("--annotations", type=str, required=True, default='result_for_streaming.json')
    parser.add_argument("--language", type=str, required=True, default='en')
    parser.add_argument("--memory_search_top_k", type=int, default=1)
    parser.add_argument("--ppl", action="store_true", help="weather to calculate ppl")
    parser.add_argument("--multi_modal_memory", action="store_true", help="weather to open multi-modal memory")
    

    return parser.parse_args()

def longva_inference_with_embedding(question, num_frames, conv_mode, model, tokenizer, chat, short_memory_buffer_cache, long_memory_tree_cache, history_prompt=None, backend_adapter=None):
    
    global feature_bank
    
    if history_prompt is not None:
        if _supports_mm_start_end(model, backend_adapter):
            qs = history_prompt + DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + question
        else:
            qs = history_prompt + DEFAULT_IMAGE_TOKEN + '\n' + question
    else:
        if _supports_mm_start_end(model, backend_adapter):
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + question
        else:
            qs = DEFAULT_IMAGE_TOKEN + '\n' + question

    # print("Question:{}".format(qs))
    
    conv = conv_templates[conv_mode].copy()
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()
    print("Prompt:{}".format(prompt))
    input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')
    input_ids = input_ids.unsqueeze(0).cuda()
    # ques_ids = ques_ids.unsqueeze(0).cuda()
    # print("input",input_ids)
    # print("ques",ques_ids)
    # print("image size 1 :{}".format(image_sizes))
    target_device = _generation_device(model)
    short_memory_cat = torch.cat(short_memory_buffer_cache)
    short_memory_embedding = short_memory_cat.view(
        -1, short_memory_buffer_cache[0].shape[-1]
    ).to(target_device) # [4x576, 4096]
    short_memory_modalities = merge_memory_modality_spans(short_memory_buffer_cache)
    print("short_memory_embedding", short_memory_embedding.shape)
    time_0 = time.time()
    # with threading.Lock():
    question_ids = tokenizer(question).input_ids
    question_embeddings  = model.get_model().embed_tokens(
        torch.tensor(question_ids, dtype=torch.long, device=target_device)
    ) # num_text_token 4096
    if long_memory_tree_cache is not None:
        long_memory_list = search_tree(long_memory_tree_cache, torch.cat([question_embeddings, short_memory_embedding], dim=0))
        print("long memory list:{}".format(len(long_memory_list)))
        long_memory_embeddings = torch.cat(long_memory_list, dim=0).view(
            -1, long_memory_list[0].shape[-1]
        ).to(target_device) # [40x36, 4096]
        print("long_memory_embeddings", long_memory_embeddings.shape)
        
        image_embeddings = torch.cat([short_memory_embedding, long_memory_embeddings], dim=0)
        # visualize_memory_feature_with_PCA(feature_bank, long_memory_list, clustering=5, same_color=False, only_most_important=False)
        
    else:
        image_embeddings = short_memory_embedding
    
    
    time_1 = time.time()
    
    if backend_adapter is not None:
        outputs = backend_adapter.generate_answer(
            prompt,
            model,
            tokenizer,
            image_embeddings,
            temperature=args.temperature,
            top_p=args.top_p,
            num_beams=args.num_beams,
            max_new_tokens=512,
        )
    else:
        with torch.inference_mode():
            output_ids = model.generate_with_image_embedding(
                input_ids,
                image_embeddings=[image_embeddings],
                modalities=["video"],
                # question_ids=ques_ids,
                # modalities="image",
                do_sample=True if args.temperature > 0 else False,
                temperature=args.temperature,
                top_p=args.top_p,
                num_beams=args.num_beams,
                max_new_tokens=512,
                use_cache=False)

        outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
    time_2 = time.time()
    # Perform inference and play the generated audio
    # wavs = chat.infer([outputs])
    # Audio(wavs[0], rate=24_000, autoplay=True)
    # Save the generated audio 
    # torchaudio.save("output.wav", torch.from_numpy(wavs[0]), 24000)
    
    print("process time:{}, generate time:{}".format((time_1 - time_0), (time_2 - time_1)))
    
    return outputs, (time_1 - time_0), (time_2 - time_1)

def longva_inference_with_embedding_multi_modal(question, num_frames, conv_mode, model, embedding_model, tokenizer, embedding_tokenizer, chat, short_memory_buffer_cache, long_memory_tree_cache, history_prompt=None, backend_adapter=None, answer_timing=None):
    
    # global feature_bank
    # global start_time, end_time

    # ques_ids = ques_ids.unsqueeze(0).cuda()
    # print("input",input_ids)
    # print("ques",ques_ids)
    # print("image size 1 :{}".format(image_sizes))
    target_device = _generation_device(model)
    short_memory_cat = torch.cat(short_memory_buffer_cache)
    short_memory_embedding = short_memory_cat.view(
        -1, short_memory_buffer_cache[0].shape[-1]
    ).to(target_device) # [4x576, 4096]
    short_memory_modalities = merge_memory_modality_spans(short_memory_buffer_cache)
    time_0 = time.time()
    # with threading.Lock():
    if long_memory_tree_cache is not None:
        if (
            backend_adapter is not None
            and backend_adapter.use_feature_memory_retrieval()
            and not backend_adapter.use_text_memory_retrieval()
        ):
            long_memory_list, long_memory_text_list = fast_search_tree_multi_modal_with_feature_embedding(
                long_memory_tree_cache,
                short_memory_embedding,
            )
        else:
            long_memory_list, long_memory_text_list = fast_search_tree_multi_modal_with_embedding(long_memory_tree_cache, 
                                                                                                question, 
                                                                                                short_memory_embedding, 
                                                                                                embedding_model, 
                                                                                                embedding_tokenizer)
        # long_memory_list, long_memory_text_list = search_tree_multi_modal(long_memory_tree_cache, question_embeddings, short_memory_embedding, model, tokenizer)
        
        print("long memory list:{}".format(len(long_memory_list)))
        print("long memory text list:{}".format(len(long_memory_text_list)))
        
        long_memory_cat = torch.cat(long_memory_list, dim=0)
        long_memory_embeddings = long_memory_cat.view(
            -1, long_memory_list[0].shape[-1]
        ).to(target_device) # [40x36, 4096]
        long_memory_modalities = merge_memory_modality_spans(long_memory_list)
        
        print("long_memory_embeddings", long_memory_embeddings.shape)
        print("short_memory_embedding", short_memory_embedding.shape)
        most_fine_grad_text = long_memory_text_list[-1]
        
        image_embeddings = torch.cat([short_memory_embedding, long_memory_embeddings], dim=0)
        memory_modalities = short_memory_modalities + long_memory_modalities
        
    else:
        image_embeddings = short_memory_embedding
        memory_modalities = short_memory_modalities
        most_fine_grad_text = None
        # most_fine_grad_text = None
    
    # prm = "In addition, the text caption memory information articles most relevant to the current problem is '{most_fine_grad_text}'. \
    #     Please take advantage of the provided image embed and the previously mentioned contextual information to answer the following questions: "
    
    prm = "In addition, the text caption memory information articles most relevant to the current problem is '{most_fine_grad_text}'. \
        The image information you currently see and recall in the {image_token} is equally important as the contextual information mentioned earlier. \
        Sometimes the contextual information does not contain a direct answer to the question. \
        You need to synthesize this information and give an answer to the following question:"
        #  Please use the image information you currently see and recall at {image_token} as well as the previously mentioned contextual information to answer the following question: "
    notion = "" if os.environ.get("STREAMCHAT_DISABLE_UNCERTAIN_INSTRUCTION", "0").strip() == "1" else "DO NOT OUTPUT ANY EXPLANATORY TEXT THAT IS UNCERTAIN ABOUT THE CURRENT QUESTION."
    prm_wo_history = "For now you do not need history context to answer the following question:"
    
    if history_prompt is not None:
        if most_fine_grad_text is not None:
            if _supports_mm_start_end(model, backend_adapter):
                qs = history_prompt + prm.format(most_fine_grad_text=most_fine_grad_text, image_token=_prompt_image_token(backend_adapter)) + DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + question + notion
            else:
                qs = history_prompt + prm.format(most_fine_grad_text=most_fine_grad_text, image_token=_prompt_image_token(backend_adapter)) + '\n' + question + notion
        else:
            if _supports_mm_start_end(model, backend_adapter):
                qs = history_prompt + DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + question + notion
            else:
                qs = history_prompt + '\n' + question + notion
    else:
        if _supports_mm_start_end(model, backend_adapter):
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + question + notion
        else:
            if most_fine_grad_text is not None:
                qs = prm.format(most_fine_grad_text=most_fine_grad_text, image_token=_prompt_image_token(backend_adapter)) + '\n' + question + notion
            else:
                qs = prm_wo_history + '\n' + question + notion

    
    conv = conv_templates[conv_mode].copy()
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()
    print("Prompt:{}".format(prompt))
    time_1 = time.time()
    end_time = time.time()
    # delay_time = end_time - start_time
    delay_time = time_1 - time_0

    image_embeddings, memory_modalities = apply_fair_memory_block_budget(
        short_memory_embedding,
        short_memory_modalities,
        long_memory_embeddings if long_memory_tree_cache is not None else None,
        long_memory_modalities if long_memory_tree_cache is not None else None,
        tokenizer,
        prompt,
        answer_timing=answer_timing,
    )
    
    if backend_adapter is not None:
        generation_memory = (
            {
                "embeddings": image_embeddings,
                "modalities": memory_modalities,
            }
            if backend_adapter.get_model_family() in {"qwen3_omni", "gemma4_omni"}
            else image_embeddings
        )
        answer_max_new_tokens = int(os.environ.get("STREAMCHAT_ANSWER_MAX_NEW_TOKENS", "256"))
        outputs = _call_backend_generate_answer(
            backend_adapter,
            prompt,
            model,
            tokenizer,
            generation_memory,
            temperature=args.temperature,
            top_p=args.top_p,
            num_beams=args.num_beams,
            max_new_tokens=answer_max_new_tokens,
            generation_timing=answer_timing,
        )
        if (
            backend_adapter.get_model_family() == "qwen3_omni"
            and not str(outputs or "").strip()
            and os.environ.get("STREAMCHAT_QWEN_OMNI_EMPTY_RETRY", "1") != "0"
        ):
            relaxed_notion = (
                "Answer the question directly and concisely using the available visual, audio, "
                "and text memory. If the evidence is incomplete, provide the most likely answer "
                "rather than leaving the response empty."
            )
            retry_prompt = prompt.replace(notion, relaxed_notion)
            print("[qwen3_omni][empty_answer_retry] first answer was empty; retrying with relaxed uncertainty instruction")
            outputs = _call_backend_generate_answer(
                backend_adapter,
                retry_prompt,
                model,
                tokenizer,
                generation_memory,
                temperature=args.temperature,
                top_p=args.top_p,
                num_beams=args.num_beams,
                max_new_tokens=answer_max_new_tokens,
                generation_timing=None,
            )
    else:
        input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')
        input_ids = input_ids.unsqueeze(0).cuda()
        with torch.inference_mode():
            output_ids = model.generate_with_image_embedding(
                input_ids,
                image_embeddings=[image_embeddings],
                modalities=["video"],
                # question_ids=ques_ids,
                # modalities="image",
                do_sample=True if args.temperature > 0 else False,
                temperature=args.temperature,
                top_p=args.top_p,
                num_beams=args.num_beams,
                max_new_tokens=int(os.environ.get("STREAMCHAT_ANSWER_MAX_NEW_TOKENS", "256")),
                use_cache=False)

        outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
    time_2 = time.time()
    
    print("process time:{}, generate time:{}".format(delay_time, (time_2 - time_1)))
    
    return outputs, delay_time, (time_2 - time_1)


def updating_memory_buffer(
    buffer_cache,
    long_memory_tree,
    summarizer_model, 
    summarizer_tokenzier, 
    building_multi_modal_memory_tree,
    short_window=20,
    remember_window=5,
    tau=5,
    compress_rate=1,
    chunk_size=30,
    num_clusters=5,
    interval=10,
    audio_chunk_texts=None,
    memory_leaf_feature_chunks=None,
    short_memory_source=None,
    backend_adapter=None,
    text_summarizer_model=None,
    text_summarizer_tokenizer=None):
    """
    Thread function to handle user input.
    """
    
    if backend_adapter is not None and backend_adapter.get_model_family() == "gemma4_omni":
        captioning = (
            "You are writing a memory note from multimodal memory embeddings for a video segment. "
            "Describe only concrete visible actions, people, scene elements, on-screen text, and audible/spoken content if present. "
            "Use one concise sentence under 35 words. Do not mention prompts, tokens, uncertainty, missing context, or generic labels like human/object unless visually necessary."
        )
    else:
        captioning = "Please describe what you see in this video in as much detail as possible from a first-person perspective, including the surrounding environment, what objects are there, etc."
    # summarize = 
    
    if _supports_mm_start_end(summarizer_model, backend_adapter):
        qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + captioning
    else:
        qs = DEFAULT_IMAGE_TOKEN + '\n' + captioning
            
    conv = conv_templates["qwen_1_5_ego"].copy()
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)
    captioning_prompt = conv.get_prompt()
    
    # no_more_update = False
    # print("stop_all_thread_signal", stop_all_thread_signal)
    # while not stop_all_thread_signal:
    # while not stop_all_thread_signal.is_set():
    # if not start_inference_triger and finish_infernece:
    
    # if len(feature_bank) > 20:
    # print("update_event", update_event)
    # if update_event:
    print("<<<< start updating memory >>>>")
    # update_event.wait()
    # video_reader_event.clear()
    
    # buffer_cache
    # print("buffer_cache",len(buffer_cache))
    # assert 1==2
    # if len(buffer_cache) > 8:
    ############# building short memory ###################
    # print("<<<<<<< building short memory >>>>>>>>>>>")
    short_source = short_memory_source if short_memory_source is not None else buffer_cache
    if len(short_source) > short_window:
    # assert len(feature_bank) > short_window
        waite_FIFO = short_source[-short_window:]
    else:
        short_window = len(short_source)
        waite_FIFO = short_source
    # assert len(waite_FIFO) > remember_window
    if remember_window > len(waite_FIFO):
        remember_window_set = len(waite_FIFO)
    else:
        remember_window_set =  remember_window
    
    forgetting_probs = calculate_forgetting_probabilities(short_window, tau=tau) # note: tau needs to be set lower
    
    print("buffer_cache:{}".format(len(buffer_cache)))
    print("remember windows:{}".format(remember_window_set))
    print("waite_FIFO:{}".format(len(waite_FIFO)))
    print("forgetting_probs:{}".format(forgetting_probs))
    short_memory_buffer = select_data_without_replacement(waite_FIFO, forgetting_probs, remember_window_set)
    
    ############# building long memory with image captioning ###################
    
    # if compress_rate > 1:
    #     compressed_spatial_feature_list = compress_spatial_features(buffer_cache, compress_rate) # len 
    # else:
    #     compressed_spatial_feature_list = buffer_cache
    # print("buffer_cache",len(buffer_cache))
    if memory_leaf_feature_chunks is not None:
        chunk_feature_list = memory_leaf_feature_chunks
    elif backend_adapter is not None and backend_adapter.use_feature_memory_retrieval():
        chunk_feature_list = [[feature] for feature in buffer_cache]
    else:
        chunk_feature_list = [buffer_cache[i:i + chunk_size] for i in range(0, len(buffer_cache), chunk_size)] # length100 
    k_means_chunk_feature_list = []
    summarizer_chunk_feature_list = []
    summarizer_audio_chunk_texts = []
    refined_audio_chunk_texts = list(audio_chunk_texts or [])
    for chunk_index, chunk_feature in enumerate(chunk_feature_list):
        if not chunk_feature:
            continue
        combined_feature = torch.cat(chunk_feature)
        if len(chunk_feature) > chunk_size:
            raw_spans = merge_memory_modality_spans(chunk_feature)
            memory_feature, labels = weighted_kmeans_feature(combined_feature, num_clusters)
            set_memory_modality_spans(
                memory_feature,
                compress_memory_modality_spans(raw_spans, memory_token_length(memory_feature)),
            )
            if chunk_index < len(refined_audio_chunk_texts):
                refined_audio_chunk_texts[chunk_index] = _refine_audio_text_by_kmeans_labels(
                    refined_audio_chunk_texts[chunk_index],
                    labels,
                    memory_feature.shape[0],
                )
        else:
            memory_feature = combined_feature
            attach_merged_memory_spans(memory_feature, chunk_feature)
        k_means_chunk_feature_list.append(memory_feature)
        summarizer_chunk_feature_list.append(chunk_feature)
        summarizer_audio_chunk_texts.append(
            refined_audio_chunk_texts[chunk_index] if chunk_index < len(refined_audio_chunk_texts) else ""
        )
    if not k_means_chunk_feature_list:
        fallback_feature = torch.cat(buffer_cache)
        attach_merged_memory_spans(fallback_feature, buffer_cache)
        k_means_chunk_feature_list.append(fallback_feature)
        summarizer_chunk_feature_list = [buffer_cache]
        summarizer_audio_chunk_texts = refined_audio_chunk_texts[:1]
    # print("k_means_chunk_feature_list", k_means_chunk_feature_list[0].shape) #30 144 4096
    # print("chunk_feature_list", len(chunk_feature_list)) 
    # print("<<<<<<< building long memory tree >>>>>>>>>>>")
    long_memory_tree = fast_building_memory_tree_summarize_token(k_means_chunk_feature_list, 
                                                                    num_clusters, 
                                                                    interval, 
                                                                    summarizer_model, 
                                                                    captioning_prompt, 
                                                                    summarizer_tokenzier, 
                                                                    summarizer_chunk_feature_list,
                                                                    long_memory_tree,
                                                                    audio_chunk_texts=summarizer_audio_chunk_texts,
                                                                    backend_adapter=backend_adapter,
                                                                    text_summarizer_model=text_summarizer_model,
                                                                    text_summarizer_tokenizer=text_summarizer_tokenizer)
    depth_count = count_nodes_by_depth(long_memory_tree)

    print("Node depth statistics:")
    for depth, count in depth_count.items():
        print(f"{BLUE}Depth {depth}{RESET}: {count} nodes")
    print("<<<<<<< memory update finish >>>>>>>>>>>")    
    # else:
    #     print("<<<< low cache mode not need long memory >>>>")
    #     short_memory_buffer = [buffer_cache[i] for i in range(len(buffer_cache))]
    #     long_memory_tree = None
    #     print("short_memory_buffer", len(short_memory_buffer))
    
    assert len(short_memory_buffer) > 0, "No memory ?"
    
    # update_event.clear()
    # update_event = False
    # print("update_event", update_event)
    # start_inference_event.set()
    # video_reader_event.set()
    return long_memory_tree, short_memory_buffer
    
def user_input_thread(input_queue, pause_event):
    """
    Thread function to handle user input.
    """
    while True:
        pause_event.wait()
        question = input("User Instruction: ")
        input_queue.put(question)
        if question.lower() == 'exit':
            break
        # Pause the user input thread
        pause_event.clear()

# def video_reader_thread_with_embedding(
#     cap, 
#     total_frames, 
#     frame_rate, 
#     image_processor, 
#     model, 
#     start,  # added: video processing start time (seconds)
#     end,    # added: video processing end time (seconds)
#     device,
#     chunk_size=30,
#     ):
#     """
#     Thread function to read video frames and put them into a queue.
#     """
#     # compute the start and end frames
#     start_frame = int(start * frame_rate)
#     end_frame = int(end * frame_rate)

#     # clamp the start and end frames to the valid frame range
#     start_frame = max(0, start_frame)
#     end_frame = min(total_frames, end_frame)

#     current_frame_number = 0
#     last_frame = None
#     change_time = 0
#     feature_bank = []

#     print(" Streat from {} and end with {}".format(start, end))
#     pbar = tqdm(total=(end_frame - start_frame), desc="Processing Video", unit="frame")

#     # process the video from the given start frame
#     cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

#     # for current_frame_number in range(start_frame, end_frame):
#     while current_frame_number < end_frame:
#         ret, frame = cap.read()
#         if not ret:
#             break

#         current_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         if current_frame_number > start_frame:
#             # use optical flow to detect scene changes
#             with torch.no_grad():
#                 is_change, mean_mag, current_frame_tensor = Optical_flow(last_frame, current_frame, image_processor, model, 0.4)
#             torch.cuda.empty_cache()
            
#             if is_change:
#                 change_time += 1
#                 image_embedding = model.encode_images(current_frame_tensor.unsqueeze(0).to(dtype=torch.float16))
#                 feature_bank.append(image_embedding)
        
#         last_frame = current_frame
#         current_frame_number += 1
        
#         pbar.update(1)

#     pbar.close()
#     print("feature bank:{}".format(len(feature_bank)))
    
#     return feature_bank

def video_reader_thread_with_embedding(
    cap, 
    total_frames, 
    frame_rate, 
    image_processor, 
    model, 
    start,  # added: video processing start time (seconds)
    end,    # added: video processing end time (seconds)
    device,
    sample_rate,
    chunk_size=30,
    frame_selection_mode="uniform",
    optical_flow_threshold=0.35,
    optical_flow_min_frames=0,
    optical_flow_max_frames=0,
    backend_adapter=None,
    ):
    """
    Thread function to read video frames and put them into a queue.
    """
    # Calculate start and end frames
    start_frame = int(start * frame_rate)
    end_frame = int(end * frame_rate)

    # Correct start and end frames to ensure they are within the video frame range
    start_frame = max(0, start_frame)
    end_frame = min(total_frames, end_frame)

    # Determine the number of frames to process
    total_frames_to_process = end_frame - start_frame
    if total_frames_to_process <= 0:
        return []

    num_frame = max(1, int(total_frames_to_process * sample_rate))
    print(f"{GREEN}num frame{RESET}", num_frame)
    print(f"{GREEN}total_frames_to_process{RESET}", total_frames_to_process)
    
    if num_frame > 900:
        num_frame = 200 # need constrict
    # Decide whether to sample or use every frame
    if total_frames_to_process <= chunk_size:
        # Use every frame between start and end
        frame_indices = list(range(start_frame, end_frame))
    else:
        # Calculate frame indices for equal interval sampling
        frame_indices = [
            int(start_frame + i * total_frames_to_process / num_frame)
            for i in range(num_frame)
        ]

    if frame_selection_mode == "optical_flow" and len(frame_indices) > 1:
        selected_indices = [frame_indices[0]]
        scored_indices = []
        last_rgb = None
        for candidate_index in tqdm(frame_indices, desc="Optical Flow Select", unit="frame"):
            cap.set(cv2.CAP_PROP_POS_FRAMES, candidate_index)
            ret, frame = cap.read()
            if not ret:
                continue
            current_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if last_rgb is None:
                last_rgb = current_rgb
                continue
            mean_mag = _mean_optical_flow_magnitude(last_rgb, current_rgb)
            scored_indices.append((candidate_index, mean_mag))
            if mean_mag >= optical_flow_threshold:
                selected_indices.append(candidate_index)
            last_rgb = current_rgb

        min_frames = max(0, int(optical_flow_min_frames or 0))
        if min_frames > 0 and len(selected_indices) < min(min_frames, len(frame_indices)):
            selected_set = set(selected_indices)
            for candidate_index, _ in sorted(scored_indices, key=lambda item: item[1], reverse=True):
                selected_set.add(candidate_index)
                if len(selected_set) >= min(min_frames, len(frame_indices)):
                    break
            selected_indices = sorted(selected_set)

        max_frames = max(0, int(optical_flow_max_frames or 0))
        if max_frames > 0 and len(selected_indices) > max_frames:
            selected_set = {selected_indices[0]}
            if max_frames > 1:
                selected_set.add(frame_indices[-1])
            selected_pool = [
                item for item in scored_indices if item[0] in set(selected_indices)
            ]
            for candidate_index, _ in sorted(selected_pool, key=lambda item: item[1], reverse=True):
                selected_set.add(candidate_index)
                if len(selected_set) >= max_frames:
                    break
            selected_indices = sorted(selected_set)

        if not selected_indices:
            selected_indices = [frame_indices[0]]
        if scored_indices:
            magnitudes = np.asarray([value for _, value in scored_indices], dtype=np.float32)
            mag_stats = (
                f"mag_mean={float(np.mean(magnitudes)):.3f} "
                f"mag_p50={float(np.percentile(magnitudes, 50)):.3f} "
                f"mag_p90={float(np.percentile(magnitudes, 90)):.3f} "
                f"mag_max={float(np.max(magnitudes)):.3f}"
            )
        else:
            mag_stats = "mag_stats=empty"
        print(
            f"[frame_selection] mode=optical_flow candidates={len(frame_indices)} "
            f"selected={len(selected_indices)} threshold={optical_flow_threshold} "
            f"min={min_frames} max={max_frames} {mag_stats}"
        )
        frame_indices = selected_indices
    else:
        frame_indices = list(frame_indices)

    # feature_bank = []
    frame_images = []

    print("Starting from {} and ending with {}".format(start, end))
    pbar = tqdm(total=len(frame_indices), desc="Processing Video", unit="frame")

    for current_frame_number in frame_indices:
        # Set the position to the current frame number
        cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame_number)
        ret, frame = cap.read()
        if not ret:
            break

        current_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_images.append(Image.fromarray(current_frame))
        
        pbar.update(1)

    if backend_adapter is not None:
        feature_bank = backend_adapter.encode_frames(frame_images, image_processor, model, device)
        bs = len(feature_bank)
    else:
        frame_bank = [
            process_images_ours([frame_image], image_processor, model.config).to(device)
            for frame_image in frame_images
        ]
        with torch.no_grad():
            all_frame_tensor = torch.cat(frame_bank, dim=0).to(dtype=torch.float16)
            print("all_frame_tensor:{}".format(all_frame_tensor.shape))
            image_embedding = model.encode_images(all_frame_tensor)
            bs = image_embedding.shape[0]
            feature_bank = [image_embedding[i:i+1] for i in range(bs)]
    
    
    pbar.close()
    print("Feature bank size: {}".format(len(feature_bank)))
    assert len(feature_bank) == bs  
    return feature_bank
    
# def video_reader_thread_with_embedding_sample(
#     cap, 
#     total_frames, 
#     frame_rate, 
#     image_processor, 
#     model, 
#     start,  # Video processing start time (in seconds)
#     end,    # Video processing end time (in seconds)
#     num_frame,  # Number of frames to sample
#     device
# ):
#     """
#     Thread function to read video frames and put them into a queue.
#     """
#     # Calculate start and end frames
#     start_frame = int(start * frame_rate)
#     end_frame = int(end * frame_rate)

#     # Correct start and end frames to ensure they are within the video frame range
#     start_frame = max(0, start_frame)
#     end_frame = min(total_frames, end_frame)

#     # Calculate frame indices for equal interval sampling
#     frame_indices = [
#         int(start_frame + i * (end_frame - start_frame) / num_frame)
#         for i in range(num_frame)
#     ]

#     feature_bank = []

#     print("Starting from {} and ending with {}".format(start, end))
#     pbar = tqdm(total=len(frame_indices), desc="Processing Video", unit="frame")

#     for current_frame_number in frame_indices:
#         # Set the position to the current frame number
#         cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame_number)
#         ret, frame = cap.read()
#         if not ret:
#             break

#         current_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

#         # Directly encode the current frame
#         with torch.no_grad():
#             current_frame_tensor = image_processor(current_frame)
#             image_embedding = model.encode_images(current_frame_tensor.unsqueeze(0).to(device=device, dtype=torch.float16))
#             feature_bank.append(image_embedding)
        
#         pbar.update(1)

#     pbar.close()
#     print("Feature bank size: {}".format(len(feature_bank)))
    
#     return feature_bank
       
def inference_thread_with_memory_and_dialogue_retrival_test(
    long_memory_tree_cache,
    short_memory_buffer_cache,
    fps, 
    model, 
    embedding_model, 
    tokenizer, 
    embedding_tokenizer, 
    time_line, 
    num_frames, 
    conv_mode, 
    chat, 
    memory_config, 
    args, 
    save_file,
    question,
    labels,
    qa_class,
    time,
    output_loss=False,
    backend_adapter=None,
    answer_timing=None) -> Tuple[Any, Dict[str, Any]]:
    """
    Thread function to run inference on video frames.

    Returns (model_output, text_memory_retrieval_debug) where the latter matches
    ``build_prompt_with_search_memory_only_related(..., return_retrieval_debug=True)``.
    """
    
    print("time_line", [t*fps for t in time_line])
    
            
    process_time_bank = []
    generate_time_bank = []
    # time_step = []
    # all_ppl = []
    # avg_ppl = []
    # count = 0
        
    user_memory = memory_config['user_memory']
    user_name = memory_config['user_name']
    user_memory_index = memory_config['user_memory_index']
    local_memory_qa = memory_config['local_memory_qa']
    only_related_prompt = memory_config['only_related_prompt']
    # new_user_meta_prompt = memory_config['new_user_meta_prompt']
    user_keyword = memory_config['user_keyword']
    ai_keyword = memory_config['ai_keyword']
    boot_actual_name = memory_config['boot_actual_name']
    memory = memory_config['memory']
    
    # while not stop_all_thread_signal.is_set():

    # if not update_event and start_inference_event.wait():
    # if start_inference_triger:
    with open(save_file, 'r', encoding='utf-8') as file:
        existing_data = json.load(file)
    # start_inference_triger = False
    # finish_infernece = False
    # short_memory_buffer_cache = short_memory_buffer
    # long_memory_tree_cache = long_memory_tree
    print("<<<< transfer finish and start to inference >>>>")
    
    with torch.no_grad():
        print("<<<< Retrival Context >>>>")
        searched_history, retrieval_debug = build_prompt_with_search_memory_only_related(
            question,
            user_name,
            user_memory_index,
            local_memory_qa,
            only_related_prompt,
            user_keyword,
            ai_keyword,
            boot_actual_name,
            return_retrieval_debug=True,
        )
        print("<<<< context retrieval finished  >>>>")
        # print("searched_history:{}".format(searched_history))

        
        output, process_time, generate_time = longva_inference_with_embedding_multi_modal(question, num_frames, 
                                                                            conv_mode, model, embedding_model,
                                                                            tokenizer, embedding_tokenizer, chat, 
                                                                            short_memory_buffer_cache, long_memory_tree_cache, searched_history,
                                                                            backend_adapter=backend_adapter, answer_timing=answer_timing)
    print("LongVA:", output)
    existing_data.append(
        {
            "time": time,
            "question": question,
            "retrieval_question": question,
            "text_memory_retrieval": retrieval_debug,
            "label": labels,
            "predict": output,
            "class": qa_class,
            "process_time": process_time,
        }
    )
    process_time_bank.append(process_time)
    generate_time_bank.append(generate_time)
    # time_step.append(length)
    
    # print("LLaVA:", output)
    
    # # update memory 
    # b = [[question, output]]
    # # a, b = [[y[0], convert_to_markdown(y[1])] for y in history] ,history 
    # if user_name:
    #     memory = save_local_memory(memory,b,user_name,args)
    
    # _,_,memory,user_name,user_memory_index = enter_name(user_name,memory,local_memory_qa,args)
    
    torch.cuda.empty_cache()
    
    with open(save_file, 'w', encoding='utf-8') as file:
        json.dump(existing_data, file, ensure_ascii=False, indent=4)

    return output, retrieval_debug
    
                        
def run_inference(args):
    """
    Run inference on Video QA DataSetå.

    Args:
        args: Command-line arguments.
    """

    disable_torch_init()
    main_device = "cuda:0"
    
    inference_mode = args.mode
    model_path = os.path.expanduser(args.model_name)
    model_name = get_model_name_from_path(model_path)
    print("{}/{}".format(model_name, model_path))
    
    print("Initialize in LongVA-7B-DPO version:{} in {} mode !".format(args.conv_mode, inference_mode))
    tokenizer, model, image_processor, context_len = load_pretrained_model(model_path, None, "llava_qwen", device_map=main_device)
    
    print("Initialize in LongVA-7B-DPO version:{} in {} GPU1 !".format(args.conv_mode, inference_mode))
    _, model_cuda_1, _, _ = load_pretrained_model(model_path, None, "llava_qwen", device_map="cuda:1")
    print("model_cuda_1 device:{}".format(model_cuda_1.device))
    # 1. load model
    embedding_model_id = 'Your mxbai-colbert-large-v1 model path'
    embedding_tokenizer = AutoTokenizer.from_pretrained(embedding_model_id)
    embedding_model = AutoModel.from_pretrained(embedding_model_id).to(main_device)
    
    chat = None
    
    print("All model get ready !!")
    
    if args.ppl:
        print("Need to calculate PPL during test !!")
    
    all_annotations = json.load(open(args.annotations, 'r'))
    # random.shuffle(all_annotations)
    
    # data_path_dict = {""}
    video_dir = args.video_dir
    
    if "msvd" in video_dir:
        data_mode = "MSVD"
    elif "MSRVTT" in args.video_dir:
        data_mode = "MSRVTT"
    elif "ActiveNet" in args.video_dir:
        data_mode = "ActiveNet"
    elif "Streaming" in args.video_dir:
        data_mode = "Streaming"
    else:
        data_mode = "Others"
        
    # settings arguments for memory
    memory_chunk_size = args.chunk_size
    memory_num_clusters = args.num_clusters
    memory_interval = args.interval
    memory_short_window = args.short_window
    memory_remember_window = args.remember_window
    memory_tau = args.tau
    memory_compress_rate = args.compress_rate
    
    start = 0 # 191 219 239 217
    inference_count = 0
    infernece_limit = 4

    def find_key_by_category(category, data_dict):
        for key, categories in data_dict.items():
            if category in categories:
                return key
        return None
    
    sample_rate = args.sample_rate
    print(f"{GREEN}Our sample rate :{RESET}", sample_rate)
    print(f"{GREEN}Start Inference from : {RESET}", start)
    # if inference_mode == "on_line":
    for anno in tqdm(all_annotations):
        if inference_count < start:
            inference_count += 1
            continue
        else:
            print("Building memory context retriveler !!")
            if not os.path.exists(args.memory_basic_dir):
                print("Building memory dir !!")
                os.mkdir(args.memory_basic_dir)
                
            args.memory_file = "memory_{}.json".format(inference_count)
            memory_dir = os.path.join(args.memory_basic_dir, args.memory_file)
            save_file = args.save_file
            # print("Save ",memory_dir)
            if not os.path.exists(memory_dir):
                json.dump({},open(memory_dir,"w",encoding="utf-8"))

            if not os.path.exists(save_file):
                json.dump([],open(save_file,"w",encoding="utf-8"))
                
            language = args.language
            print("Storing memory in {} using Language:{}".format(memory_dir, language))
                
            local_memory_qa = LocalMemoryRetrieval()

            local_memory_qa.init_cfg(
                                    embedding_model="minilm-l6",
                                    embedding_device=main_device,
                                    top_k=args.memory_search_top_k,
                                    language=language)
            
            only_related_prompt = only_related_prompt_dict_ego()[language]
            
            user_keyword = '[|User|]'
            ai_keyword = '[|AI|]'
            
            boot_actual_name = "AI"
            
            memory = json.loads(open(memory_dir,"r",encoding="utf-8").read())
            user_name = "User"
            
            hello_msg,user_memory,memory,user_name,user_memory_index = enter_name(user_name,memory,local_memory_qa,args)
            print(hello_msg)
            
            memory_config = {
                "user_memory":user_memory, 
                "user_name":user_name, 
                "user_memory_index":user_memory_index, 
                "local_memory_qa":local_memory_qa, 
                "only_related_prompt":only_related_prompt, 
                "user_keyword":user_keyword, 
                "ai_keyword":ai_keyword, 
                "boot_actual_name":boot_actual_name, 
                "language":language,
                "memory": memory
            }
            
            print("Memory context retriveler building finished !!")
        
            video_name = anno['info']['video_path']
            class_1 = anno['info']['class_1']
            # class_2 = anno['info']['class_2']
            
            file_dir = os.path.join(video_dir, class_1)
            
            question_list = anno['breakpoint']
            time_line = [int(ques['time']) for ques in question_list]
            
            video_path = os.path.join(file_dir, video_name)
            
            assert os.path.exists(video_path), "{} not exist ".format(video_path)
            # if not os.path.exists(video_path):
                # break        
            # video_path = args.video_dir
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_rate = int(cap.get(cv2.CAP_PROP_FPS))
            
            # current_frame = 0
            frame_line = [0] + time_line
            
            long_memory_tree = None

            print("time line :{}".format(time_line))
            
            for questions, star, end in zip(question_list, frame_line[:-1], frame_line[1:]):
                
                question = questions["question"]
                labels = questions["answer"]
                qa_class= questions["class"]
                num_frames = args.num_frames
                # print("For present model, we only support {} frames video".format(num_frames))
                # User input to control the start of model inference
                
                print("Start inference for all video !!")
                # start_inference_triger = False
                # finish_infernece = True        
                
                # feature_bank = video_reader_thread_with_embedding(
                #     cap, 
                #     total_frames, 
                #     frame_rate, 
                #     image_processor, 
                #     model, 
                #     star, 
                #     end,
                #     main_device
                # )
                feature_bank = video_reader_thread_with_embedding(
                    cap, 
                    total_frames, 
                    frame_rate, 
                    image_processor, 
                    model, 
                    star, 
                    end,
                    main_device,
                    sample_rate,
                    chunk_size=memory_chunk_size
                )
                
                if len(feature_bank) > 0:
                    long_memory_tree, short_memory_buffer = updating_memory_buffer(
                        feature_bank,
                        long_memory_tree,
                        model_cuda_1, 
                        tokenizer, 
                        args.multi_modal_memory,
                        short_window=memory_short_window,
                        remember_window=memory_remember_window,
                        tau=memory_tau,
                        compress_rate=memory_compress_rate,
                        chunk_size=memory_chunk_size,
                        num_clusters=memory_num_clusters,
                        interval=memory_interval
                    )
                
                output, _ = inference_thread_with_memory_and_dialogue_retrival_test(
                    long_memory_tree,
                    short_memory_buffer,
                    frame_rate, 
                    model, 
                    embedding_model,  
                    tokenizer, 
                    embedding_tokenizer, 
                    time_line, 
                    args.num_frames, 
                    args.conv_mode, 
                    chat, 
                    memory_config, 
                    args, 
                    save_file, 
                    question,
                    labels,
                    qa_class,
                    end,
                    args.ppl
                )
                
                # update memory 
                print("Update user memory !!")
                b = [[question, output]]
                # a, b = [[y[0], convert_to_markdown(y[1])] for y in history] ,history 
                if user_name:
                    memory = save_local_memory(memory,b,user_name,args)
                
                _, user_memory,memory,user_name,user_memory_index = enter_name(user_name,memory,local_memory_qa,args)
                
                memory_config["user_memory"] = user_memory
                memory_config["memory"] = memory
                memory_config["user_memory_index"] = user_memory_index
                
               
                # torch.cuda.empty_cache()
                
            inference_count += 1
            # if inference_count > infernece_limit:
            #     print("infernece finished !!")
                
            #     break


if __name__ == "__main__":
    args = parse_args()
    run_inference(args)
