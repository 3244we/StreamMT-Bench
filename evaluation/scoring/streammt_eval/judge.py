"""Local Hugging Face chat model used as the fact decomposer and entailment judge.

Default setting: Qwen/Qwen3.5-9B, thinking disabled, greedy decoding,
max_new_tokens = 512.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from . import DEFAULT_JUDGE_MODEL


@dataclass
class GenerationConfig:
    max_new_tokens: int = 512
    temperature: float = 0.0  # 0 => greedy decoding
    top_p: float | None = None


class LocalChatModel:
    """Thin wrapper around AutoModelForCausalLM for single-turn chat prompts."""

    def __init__(
        self,
        model_path: str = DEFAULT_JUDGE_MODEL,
        *,
        device_map: str | dict[str, Any] = "auto",
        torch_dtype: str = "auto",
        local_files_only: bool = False,
        trust_remote_code: bool = True,
        generation: GenerationConfig | None = None,
    ) -> None:
        self.model_path = model_path
        self.generation = generation or GenerationConfig()

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=trust_remote_code, local_files_only=local_files_only
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
            device_map=device_map,
        )
        self.model.eval()

    def generate(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        try:
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer([text], return_tensors="pt")
        model_device = getattr(self.model, "device", None)
        if model_device is not None:
            inputs = inputs.to(model_device)

        do_sample = self.generation.temperature > 0
        kwargs: dict[str, Any] = {
            **inputs,
            "max_new_tokens": self.generation.max_new_tokens,
            "do_sample": do_sample,
        }
        if do_sample:
            kwargs["temperature"] = self.generation.temperature
            if self.generation.top_p is not None:
                kwargs["top_p"] = self.generation.top_p

        with self.torch.no_grad():
            output_ids = self.model.generate(**kwargs)
        generated = [output[len(input_ids):] for input_ids, output in zip(inputs.input_ids, output_ids)]
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip()
