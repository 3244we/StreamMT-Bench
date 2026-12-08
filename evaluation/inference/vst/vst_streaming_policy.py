"""Pure policies for causal VST with a shared visual/ASR/thought budget."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Budget:
    total: int = 4096
    thought: int = 1024
    asr: int = 384
    max_frames: int = 120
    fps: float = 2.0
    thought_new_tokens: int = 256

    def validate(self):
        assert self.total > self.thought + self.asr > 0
        assert self.thought > self.thought_new_tokens + 32
        assert self.fps > 0 and self.max_frames >= 2

    def frames(self, tokens_per_pair, memory_tokens=0, asr_tokens=0):
        assert 0 <= memory_tokens <= self.thought
        assert 0 <= asr_tokens <= self.asr
        available = self.total - memory_tokens - asr_tokens
        frames = min(self.max_frames // 2, available // tokens_per_pair) * 2
        if frames < 2:
            raise ValueError('No room for one temporal visual group')
        return frames, available

    def clip_seconds(self, tokens_per_pair):
        frames, _ = self.frames(tokens_per_pair, self.thought, self.asr)
        return frames / self.fps


def memory_text(entries):
    return ''.join(f'Time={e["start"]:.3f}-{e["end"]:.3f}s\n{e["text"]}\n' for e in entries)


def fifo(entries, tokenizer, max_tokens):
    entries = list(entries)
    while entries:
        text = memory_text(entries)
        count = len(tokenizer.encode(text, add_special_tokens=False))
        if count <= max_tokens:
            return entries, text, count
        if len(entries) == 1:
            raise ValueError('A complete thought exceeds the memory budget')
        entries.pop(0)
    return [], '', 0


def pending_clips(processed_end, query_time, clip_seconds):
    """Only completed intervals strictly before the query; never inspect q/GT."""
    if query_time < processed_end - 1e-6:
        raise ValueError('Non-monotonic video timestamps')
    result = []
    start = float(processed_end)
    while start + clip_seconds < query_time - 1e-6:
        end = start + clip_seconds
        result.append((start, end))
        start = end
    return result


def visual_frames(start, end, source_fps, capacity, sample_fps=2.0):
    if end <= start or end <= 0:
        return 0
    if source_fps and math.floor(end * source_fps) <= math.floor(start * source_fps):
        return 0
    target = max(2, int(math.ceil((end - start) * sample_fps)))
    return max(2, min(capacity, (target + 1) // 2 * 2))


def evidence_tokens(visual, asr, memory, budget):
    total = int(visual) + int(asr) + int(memory)
    if total > budget:
        raise ValueError(f'Evidence budget exceeded: {visual}+{asr}+{memory}={total}>{budget}')
    return total


def bounded_asr(text, tokenizer, max_tokens):
    """Keep a Unicode-safe recent suffix, bounded AFTER final re-tokenization.

    Token suffix -> decode -> encode need not preserve token count. Trim the
    source string, never a final multimodal prompt or a partial UTF-8 token.
    """
    if max_tokens < 0:
        raise ValueError('Negative ASR budget')
    text = text.strip() if max_tokens else ''
    while text:
        count = len(tokenizer.encode(text, add_special_tokens=False))
        if count <= max_tokens:
            return text, count
        remove = max(1, math.ceil(len(text) * (count-max_tokens) / count))
        text = text[remove:].lstrip()
    return '', 0


def answer_span(text):
    """Character interval for final answer, excluding thoughts and box syntax."""
    offset = 0
    if '</think>' in text:
        offset = text.rfind('</think>') + len('</think>')
    elif '<think>' in text:
        return None  # Incomplete reasoning is not a final answer.
    marker = text.rfind('\\boxed{', offset)
    if marker >= 0:
        start = marker + len('\\boxed{')
        level = 1
        for index in range(start, len(text)):
            if text[index] == '{': level += 1
            elif text[index] == '}': level -= 1
            if not level:
                end = index
                break
        else:
            end = len(text)
    else:
        start, end = offset, len(text)
    while start < end and text[start].isspace(): start += 1
    while end > start and text[end-1].isspace(): end -= 1
    return (start, end) if start < end else None


def answer_token_time(tokenizer, token_ids, arrivals):
    """Locate the first token exposing final-answer content, not a thought token."""
    assert len(token_ids) == len(arrivals)
    decoded = tokenizer.decode(token_ids, skip_special_tokens=True)
    span = answer_span(decoded)
    if span is None:
        return None, None
    start, _ = span
    for index in range(len(token_ids)):
        prefix = tokenizer.decode(token_ids[:index+1], skip_special_tokens=True)
        common = 0
        for a, b in zip(prefix, decoded):
            if a != b: break
            common += 1
        if common > start:
            return arrivals[index], index
    raise ValueError('Cannot locate the first final-answer content token')


def query_clock(query_timestamp, last_answer_complete, thought_ready):
    """A later dialogue turn cannot arrive before the previous answer ends."""
    arrival = max(float(query_timestamp), float(last_answer_complete))
    return arrival, max(0.0, float(thought_ready)-arrival)


def extract_answer(text):
    """Remove an outer boxed wrapper without losing nested braces."""
    span = answer_span(text)
    return text[slice(*span)] if span else ''
