from __future__ import annotations

import importlib.util
import gc
import json
import math
import os
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import torch
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer

from longva.constants import DEFAULT_IMAGE_TOKEN, DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN
from longva.mm_utils import tokenizer_image_token
from longva.model.builder import load_pretrained_model
from utiles import process_images as process_images_ours


def _generation_device(model: Any) -> torch.device:
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        try:
            return next(model.parameters()).device
        except Exception:
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _truthy_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"", "0", "false", "no", "off"}


def _trim_host_allocator() -> None:
    """Best-effort release of freed CPU heap pages after long generation calls."""
    if os.name != "posix":
        return
    try:
        import ctypes

        libc = ctypes.CDLL("libc.so.6")
        malloc_trim = getattr(libc, "malloc_trim", None)
        if malloc_trim is not None:
            malloc_trim(0)
    except Exception:
        pass


def _release_generation_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass
    _trim_host_allocator()


class ModelBackendAdapter(ABC):
    backend_name: str

    @abstractmethod
    def get_model_family(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def load_generation_model(
        self,
        model_path: str,
        device_map: str,
        local_files_only: bool,
        loader_model_name: Optional[str] = None,
    ) -> Tuple[Any, Any, Any]:
        raise NotImplementedError

    @abstractmethod
    def load_memory_model(
        self,
        model_path: str,
        device_map: str,
        local_files_only: bool,
        loader_model_name: Optional[str] = None,
    ) -> Any:
        raise NotImplementedError

    @abstractmethod
    def build_image_processor(self, model: Any, image_processor: Any) -> Any:
        raise NotImplementedError

    @abstractmethod
    def encode_frames(
        self,
        frame_images: Iterable[Image.Image],
        image_processor: Any,
        model: Any,
        device: str,
    ) -> List[torch.Tensor]:
        raise NotImplementedError

    @abstractmethod
    def generate_answer(
        self,
        prompt: str,
        model: Any,
        tokenizer: Any,
        image_embeddings: Optional[torch.Tensor],
        temperature: float,
        top_p: Optional[float],
        num_beams: int,
        max_new_tokens: int,
        generation_timing: Optional[Dict[str, float]] = None,
    ) -> str:
        raise NotImplementedError

    @abstractmethod
    def supports_mm_start_end(self, model: Any) -> bool:
        raise NotImplementedError

    def get_prompt_image_token(self) -> str:
        return DEFAULT_IMAGE_TOKEN

    def supports_audio_memory(self) -> bool:
        return False

    def encode_audio_file(
        self,
        audio_path: Path,
        processor: Any,
        model: Any,
        device: str,
    ) -> Optional[torch.Tensor]:
        raise NotImplementedError(f"{self.backend_name} does not support audio memory encoding.")

    def use_feature_memory_retrieval(self) -> bool:
        return False

    def use_text_memory_retrieval(self) -> bool:
        return False

    def prefer_native_memory_descriptions(self) -> bool:
        return False

    def describe_audio_visual_clip(
        self,
        image_paths: List[Path],
        audio_path: Optional[Any],
        processor: Any,
        model: Any,
        prompt: str,
        max_new_tokens: int = 96,
        generation_timing: Optional[Dict[str, Any]] = None,
    ) -> str:
        raise NotImplementedError(f"{self.backend_name} does not support native audio-visual description.")


class LongVAQwenAdapter(ModelBackendAdapter):
    backend_name = "longva_qwen"

    def get_model_family(self) -> str:
        return self.backend_name

    def load_generation_model(
        self,
        model_path: str,
        device_map: str,
        local_files_only: bool,
        loader_model_name: Optional[str] = None,
    ) -> Tuple[Any, Any, Any]:
        tokenizer, model, image_processor, _ = load_pretrained_model(
            model_path,
            None,
            loader_model_name or "llava_qwen",
            device_map=device_map,
        )
        return tokenizer, model, image_processor

    def load_memory_model(
        self,
        model_path: str,
        device_map: str,
        local_files_only: bool,
        loader_model_name: Optional[str] = None,
    ) -> Any:
        _, model, _, _ = load_pretrained_model(
            model_path,
            None,
            loader_model_name or "llava_qwen",
            device_map=device_map,
        )
        return model

    def build_image_processor(self, model: Any, image_processor: Any) -> Any:
        return getattr(image_processor, "image_processor", image_processor)

    def encode_frames(
        self,
        frame_images: Iterable[Image.Image],
        image_processor: Any,
        model: Any,
        device: str,
    ) -> List[torch.Tensor]:
        frame_bank = [
            process_images_ours([frame_image], image_processor, model.config).to(device)
            for frame_image in frame_images
        ]
        if not frame_bank:
            return []
        with torch.no_grad():
            all_frame_tensor = torch.cat(frame_bank, dim=0).to(dtype=torch.float16)
            image_embedding = model.encode_images(all_frame_tensor)
        return [image_embedding[i : i + 1] for i in range(image_embedding.shape[0])]

    def generate_answer(
        self,
        prompt: str,
        model: Any,
        tokenizer: Any,
        image_embeddings: Optional[torch.Tensor],
        temperature: float,
        top_p: Optional[float],
        num_beams: int,
        max_new_tokens: int,
        generation_timing: Optional[Dict[str, float]] = None,
    ) -> str:
        device = _generation_device(model)
        input_ids = tokenizer_image_token(prompt, tokenizer, -200, return_tensors="pt")
        input_ids = input_ids.unsqueeze(0).to(device)
        image_embedding_list = [image_embeddings] if image_embeddings is not None else None
        generation_kwargs = {
            "inputs": input_ids,
            "image_embeddings": image_embedding_list,
            "modalities": ["video"],
            "do_sample": True if temperature > 0 else False,
            "temperature": temperature,
            "top_p": top_p,
            "num_beams": num_beams,
            "max_new_tokens": max_new_tokens,
            "use_cache": False,
        }

        if generation_timing is not None:
            import threading
            import time as _time

            from transformers import TextIteratorStreamer

            memory_tokens = 0
            if image_embeddings is not None:
                try:
                    memory_tokens = int(image_embeddings.shape[0])
                except Exception:
                    memory_tokens = 0
            generation_timing["streaming_first_token_enabled"] = True
            generation_timing["used_image_embedding_memory"] = image_embeddings is not None
            generation_timing["memory_token_count"] = float(memory_tokens)
            generation_timing["text_token_count"] = float(input_ids.shape[1])
            generation_timing["total_context_tokens"] = float(memory_tokens + int(input_ids.shape[1]))
            generation_timing["max_new_tokens"] = float(max_new_tokens)

            streamer = TextIteratorStreamer(
                tokenizer,
                skip_prompt=True,
                skip_special_tokens=True,
                timeout=600,
            )
            errors: List[BaseException] = []
            started_at = _time.time()

            def worker() -> None:
                try:
                    with torch.inference_mode():
                        model.generate_with_image_embedding(**generation_kwargs, streamer=streamer)
                except BaseException as exc:
                    errors.append(exc)
                    try:
                        streamer.on_finalized_text("", stream_end=True)
                    except Exception:
                        pass

            thread = threading.Thread(target=worker, daemon=True)
            thread.start()
            chunks: List[str] = []
            saw_first = False
            for text in streamer:
                if text and not saw_first:
                    generation_timing["first_token_sec"] = _time.time() - started_at
                    saw_first = True
                chunks.append(text)
            thread.join()
            generation_timing["full_generate_sec"] = _time.time() - started_at
            if not saw_first:
                generation_timing["first_token_sec"] = None
            if errors:
                raise errors[0]
            return "".join(chunks).strip()

        with torch.inference_mode():
            output_ids = model.generate_with_image_embedding(**generation_kwargs)
        return tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()

    def supports_mm_start_end(self, model: Any) -> bool:
        return bool(getattr(model.config, "mm_use_im_start_end", False))


class Qwen35Adapter(ModelBackendAdapter):
    backend_name = "qwen3_5"

    def get_model_family(self) -> str:
        return self.backend_name

    def get_prompt_image_token(self) -> str:
        return "visual memory"

    def _require_qwen35_runtime(self) -> None:
        if importlib.util.find_spec("transformers.models.qwen3_5") is None:
            raise RuntimeError(
                "Qwen3.5 backend requires a newer Transformers runtime with "
                "`transformers.models.qwen3_5`. The current environment does not "
                "provide it; please use an upgraded conda environment first."
            )

    def _load_max_memory(self, env_name: str) -> Optional[Dict[Any, Any]]:
        raw = os.environ.get(env_name, "").strip()
        if not raw:
            return None
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise RuntimeError(f"{env_name} must be a JSON object, got: {raw}")
        normalized: Dict[Any, Any] = {}
        for key, value in payload.items():
            normalized_key: Any = key
            if isinstance(key, str) and key.isdigit():
                normalized_key = int(key)
            normalized[normalized_key] = value
        return normalized

    def _load_dtype(self) -> torch.dtype:
        raw = os.environ.get("STREAMCHAT_QWEN_DTYPE", "float16").strip().lower()
        aliases = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        if raw not in aliases:
            raise RuntimeError(
                "STREAMCHAT_QWEN_DTYPE must be one of float16/fp16, "
                f"bfloat16/bf16, or float32/fp32; got {raw!r}"
            )
        return aliases[raw]

    def _split_visual_tokens(
        self,
        visual_embeddings: torch.Tensor,
        grid_thw: Optional[torch.Tensor],
        model: Any,
        num_frames: int,
    ) -> List[torch.Tensor]:
        if visual_embeddings.ndim != 2:
            raise RuntimeError(
                f"Qwen3.5 visual output must be 2D [tokens, hidden], got {tuple(visual_embeddings.shape)}"
            )
        if num_frames <= 0:
            return []

        total_tokens = visual_embeddings.shape[0]
        if grid_thw is None:
            base = max(1, total_tokens // num_frames)
            counts = [base] * num_frames
            counts[-1] += total_tokens - sum(counts)
        else:
            grid_list = grid_thw.tolist()
            merge_size = int(
                getattr(
                    getattr(getattr(model, "visual", None), "config", None),
                    "spatial_merge_size",
                    getattr(getattr(model.config, "vision_config", {}), "spatial_merge_size", 2)
                    if not isinstance(getattr(model.config, "vision_config", None), dict)
                    else model.config.vision_config.get("spatial_merge_size", 2),
                )
            )
            divisor = max(1, merge_size * merge_size)
            counts = [max(1, int((t * h * w) // divisor)) for t, h, w in grid_list]
            if len(counts) != num_frames:
                raise RuntimeError(
                    f"Qwen3.5 processor returned {len(counts)} image grids for {num_frames} frames."
                )
            delta = total_tokens - sum(counts)
            counts[-1] += delta

        offset = 0
        features: List[torch.Tensor] = []
        for count in counts:
            if count <= 0:
                raise RuntimeError(f"Invalid Qwen3.5 token count per frame: {counts}")
            frame_tokens = visual_embeddings[offset : offset + count]
            if frame_tokens.numel() == 0:
                raise RuntimeError(
                    f"Qwen3.5 visual token split failed: counts={counts}, total_tokens={total_tokens}"
                )
            features.append(frame_tokens.unsqueeze(0))
            offset += count
        return features

    def load_generation_model(
        self,
        model_path: str,
        device_map: str,
        local_files_only: bool,
        loader_model_name: Optional[str] = None,
    ) -> Tuple[Any, Any, Any]:
        self._require_qwen35_runtime()
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

        processor = AutoProcessor.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
        tokenizer = getattr(processor, "tokenizer", None) or AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            use_fast=False,
            local_files_only=local_files_only,
        )
        load_dtype = self._load_dtype()
        print(f"Qwen3.5-compatible generation model dtype={load_dtype}")
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path,
            local_files_only=local_files_only,
            torch_dtype=load_dtype,
            device_map=device_map,
            max_memory=self._load_max_memory("STREAMCHAT_QWEN_MAIN_MAX_MEMORY"),
        )
        return tokenizer, model, processor

    def load_memory_model(
        self,
        model_path: str,
        device_map: str,
        local_files_only: bool,
        loader_model_name: Optional[str] = None,
    ) -> Any:
        self._require_qwen35_runtime()
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

        load_dtype = self._load_dtype()
        print(f"Qwen3.5-compatible memory model dtype={load_dtype}")
        return Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path,
            local_files_only=local_files_only,
            torch_dtype=load_dtype,
            device_map=device_map,
            max_memory=self._load_max_memory("STREAMCHAT_QWEN_MEMORY_MAX_MEMORY"),
        )

    def build_image_processor(self, model: Any, image_processor: Any) -> Any:
        return getattr(image_processor, "image_processor", image_processor)

    def encode_frames(
        self,
        frame_images: Iterable[Image.Image],
        image_processor: Any,
        model: Any,
        device: str,
    ) -> List[torch.Tensor]:
        self._require_qwen35_runtime()
        frame_images = list(frame_images)
        if not frame_images:
            return []

        base_image_processor = getattr(image_processor, "image_processor", image_processor)
        batch_size = int(os.environ.get("STREAMCHAT_QWEN35_FRAME_BATCH", "24") or "24")
        if batch_size <= 0:
            batch_size = len(frame_images)
        features: List[torch.Tensor] = []

        for batch_start in range(0, len(frame_images), batch_size):
            batch_images = frame_images[batch_start : batch_start + batch_size]
            processed = base_image_processor(images=batch_images, return_tensors="pt")
            pixel_values = processed.get("pixel_values")
            if pixel_values is None:
                raise RuntimeError("Qwen3.5 processor did not return `pixel_values` for frame encoding.")
            grid_thw = processed.get("image_grid_thw")
            model_dtype = getattr(model, "dtype", None)
            if not isinstance(model_dtype, torch.dtype):
                model_dtype = self._load_dtype()
            pixel_values = pixel_values.to(device=device, dtype=model_dtype)
            image_grid_thw = grid_thw.to(device) if grid_thw is not None else None
            with torch.no_grad():
                if hasattr(model, "get_image_features"):
                    image_outputs = model.get_image_features(
                        pixel_values=pixel_values,
                        image_grid_thw=image_grid_thw,
                        return_dict=True,
                    )
                    pooled = getattr(image_outputs, "pooler_output", None)
                    if pooled is None:
                        raise RuntimeError("Qwen3.5 get_image_features() returned no `pooler_output`.")
                    for frame_tokens in pooled:
                        if frame_tokens.ndim == 2:
                            features.append(frame_tokens.unsqueeze(0).detach().cpu())
                        elif frame_tokens.ndim == 3:
                            features.append(frame_tokens.detach().cpu())
                        else:
                            raise RuntimeError(
                                f"Unexpected Qwen3.5 frame feature shape from pooler_output: {tuple(frame_tokens.shape)}"
                            )
                    del image_outputs, pooled
                else:
                    visual = getattr(model, "visual", None) or getattr(getattr(model, "model", None), "visual", None)
                    if visual is None:
                        raise RuntimeError("Qwen3.5 model does not expose a visual encoder for frame encoding.")
                    visual_embeddings = visual(pixel_values, grid_thw=image_grid_thw)
                    batch_features = self._split_visual_tokens(visual_embeddings, grid_thw, model, len(batch_images))
                    features.extend([feature.detach().cpu() for feature in batch_features])
                    del visual_embeddings, batch_features
            del processed, pixel_values, image_grid_thw
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return features

    def generate_answer(
        self,
        prompt: str,
        model: Any,
        tokenizer: Any,
        image_embeddings: Optional[torch.Tensor],
        temperature: float,
        top_p: Optional[float],
        num_beams: int,
        max_new_tokens: int,
        generation_timing: Optional[Dict[str, float]] = None,
    ) -> str:
        self._require_qwen35_runtime()
        device = _generation_device(model)
        text_inputs = tokenizer(prompt, return_tensors="pt")
        input_ids = text_inputs.input_ids.to(device)
        attention_mask = text_inputs.get("attention_mask")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, device=device)
        else:
            attention_mask = attention_mask.to(device)

        if image_embeddings is None:
            use_cache = _truthy_env("STREAMCHAT_QWEN35_TEXT_USE_CACHE", default=True)
        else:
            use_cache = _truthy_env("STREAMCHAT_QWEN35_VISUAL_USE_CACHE", default=False)

        generation_kwargs = {
            "do_sample": True if temperature > 0 else False,
            "temperature": temperature,
            "top_p": top_p,
            "num_beams": num_beams,
            "max_new_tokens": max_new_tokens,
            "use_cache": use_cache,
        }

        if generation_timing is not None:
            text_tokens = int(input_ids.shape[1])
            memory_tokens = 0
            if image_embeddings is not None:
                try:
                    memory_tokens = int(image_embeddings.shape[0])
                except Exception:
                    memory_tokens = 0
            generation_timing["used_image_embedding_memory"] = image_embeddings is not None
            generation_timing["memory_token_count"] = float(memory_tokens)
            generation_timing["text_token_count"] = float(text_tokens)
            generation_timing["total_context_tokens"] = float(text_tokens + memory_tokens)
            generation_timing["use_cache"] = bool(use_cache)

        def stream_generate(generate_call_kwargs: Dict[str, Any], skip_prompt: bool) -> str:
            import threading
            import time as _time

            from transformers import TextIteratorStreamer

            assert generation_timing is not None
            streamer = TextIteratorStreamer(
                tokenizer,
                skip_prompt=skip_prompt,
                skip_special_tokens=True,
                timeout=600,
            )
            errors: List[BaseException] = []
            started_at = _time.time()
            generation_timing["streaming_first_token_enabled"] = True
            generation_timing["max_new_tokens"] = float(max_new_tokens)

            def worker() -> None:
                try:
                    with torch.inference_mode():
                        model.generate(**generate_call_kwargs, streamer=streamer)
                except BaseException as exc:
                    errors.append(exc)
                    try:
                        streamer.on_finalized_text("", stream_end=True)
                    except Exception:
                        pass

            thread = threading.Thread(target=worker, daemon=True)
            chunks: List[str] = []
            try:
                thread.start()
                saw_first = False
                for text in streamer:
                    if text and not saw_first:
                        generation_timing["first_token_sec"] = _time.time() - started_at
                        saw_first = True
                    chunks.append(text)
                thread.join()
                generation_timing["full_generate_sec"] = _time.time() - started_at
                if not saw_first:
                    generation_timing["first_token_sec"] = None
                if errors:
                    raise errors[0]
                return "".join(chunks).strip()
            finally:
                try:
                    if thread.is_alive():
                        thread.join(timeout=1.0)
                except Exception:
                    pass
                del chunks, streamer, errors
                _release_generation_memory()

        try:
            with torch.inference_mode():
                if image_embeddings is None:
                    if generation_timing is not None:
                        generation_timing["used_inputs_embeds"] = False
                        return stream_generate(
                            {
                                "input_ids": input_ids,
                                "attention_mask": attention_mask,
                                **generation_kwargs,
                            },
                            skip_prompt=True,
                        )
                    output_ids = model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        **generation_kwargs,
                    )
                else:
                    text_embeddings = model.get_input_embeddings()(input_ids)
                    image_embeddings = image_embeddings.to(device=device, dtype=text_embeddings.dtype)
                    if image_embeddings.ndim == 2:
                        image_embeddings = image_embeddings.unsqueeze(0)
                    inputs_embeds = torch.cat([image_embeddings, text_embeddings], dim=1)
                    image_attention = torch.ones(
                        (1, image_embeddings.shape[1]),
                        dtype=attention_mask.dtype,
                        device=device,
                    )
                    merged_attention = torch.cat([image_attention, attention_mask], dim=1)
                    if generation_timing is not None:
                        generation_timing["used_inputs_embeds"] = True
                        generation_timing["memory_token_count"] = float(image_embeddings.shape[1])
                        generation_timing["text_token_count"] = float(input_ids.shape[1])
                        return stream_generate(
                            {
                                "inputs_embeds": inputs_embeds,
                                "attention_mask": merged_attention,
                                **generation_kwargs,
                            },
                            skip_prompt=False,
                        )
                    output_ids = model.generate(
                        inputs_embeds=inputs_embeds,
                        attention_mask=merged_attention,
                        **generation_kwargs,
                    )
            return tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
        finally:
            try:
                del text_inputs
            except Exception:
                pass
            try:
                del input_ids
            except Exception:
                pass
            try:
                del attention_mask
            except Exception:
                pass
            try:
                del generation_kwargs
            except Exception:
                pass
            try:
                del output_ids
            except Exception:
                pass
            try:
                del text_embeddings
            except Exception:
                pass
            try:
                del inputs_embeds
            except Exception:
                pass
            try:
                del image_attention
            except Exception:
                pass
            try:
                del merged_attention
            except Exception:
                pass
            _release_generation_memory()

    def supports_mm_start_end(self, model: Any) -> bool:
        return False


class Qwen3OmniAdapter(ModelBackendAdapter):
    backend_name = "qwen3_omni_tf"

    def get_model_family(self) -> str:
        return "qwen3_omni"

    def get_prompt_image_token(self) -> str:
        return "multimodal memory"

    def supports_audio_memory(self) -> bool:
        return True

    def use_feature_memory_retrieval(self) -> bool:
        return True

    def use_text_memory_retrieval(self) -> bool:
        return True

    def _require_qwen3_omni_runtime(self) -> None:
        if importlib.util.find_spec("transformers.models.qwen3_omni_moe") is None:
            raise RuntimeError(
                "Qwen3-Omni backend requires a Transformers runtime with "
                "`transformers.models.qwen3_omni_moe`. Use the repaired "
                "`streamchat_qwen35_try` environment."
            )

    def _load_max_memory(self, env_name: str) -> Optional[Dict[Any, Any]]:
        raw = os.environ.get(env_name, "").strip()
        if not raw:
            return None
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise RuntimeError(f"{env_name} must be a JSON object, got: {raw}")
        normalized: Dict[Any, Any] = {}
        for key, value in payload.items():
            normalized_key: Any = key
            if isinstance(key, str) and key.isdigit():
                normalized_key = int(key)
            normalized[normalized_key] = value
        return normalized

    def _thinker(self, model: Any) -> Any:
        model = getattr(model, "hf_model", model)
        return getattr(model, "thinker", model)

    def _generation_token_ids(self, tokenizer: Any) -> Dict[str, Optional[int]]:
        base_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
        eos_ids: List[int] = []
        for token_id in (
            getattr(base_tokenizer, "eos_token_id", None),
            base_tokenizer.convert_tokens_to_ids("<|im_end|>")
            if hasattr(base_tokenizer, "convert_tokens_to_ids")
            else None,
        ):
            if isinstance(token_id, int) and token_id >= 0 and token_id not in eos_ids:
                eos_ids.append(token_id)
        pad_token_id = getattr(base_tokenizer, "pad_token_id", None)
        if pad_token_id is None and eos_ids:
            pad_token_id = eos_ids[0]
        return {
            "eos_token_id": eos_ids or None,
            "pad_token_id": pad_token_id,
        }

    def _clean_generated_text(self, text: str) -> str:
        text = (text or "").strip()
        for marker in (
            "\n<|im_start|>",
            "\nuser\n",
            "\nassistant\n",
            "\nYou are a helpful assistant.",
            "\nTitle\n",
        ):
            if marker in text:
                text = text.split(marker, 1)[0].strip()
        return text

    def _split_visual_tokens(
        self,
        visual_embeddings: torch.Tensor,
        grid_thw: Optional[torch.Tensor],
        model: Any,
        num_items: int,
    ) -> List[torch.Tensor]:
        if visual_embeddings.ndim != 2:
            raise RuntimeError(
                f"Qwen3-Omni visual output must be 2D [tokens, hidden], got {tuple(visual_embeddings.shape)}"
            )
        if num_items <= 0:
            return []

        if grid_thw is None:
            base = max(1, visual_embeddings.shape[0] // num_items)
            counts = [base] * num_items
            counts[-1] += visual_embeddings.shape[0] - sum(counts)
        else:
            thinker = self._thinker(model)
            merge_size = int(
                getattr(
                    getattr(getattr(thinker, "visual", None), "config", None),
                    "spatial_merge_size",
                    getattr(getattr(thinker.config, "vision_config", None), "spatial_merge_size", 2),
                )
            )
            divisor = max(1, merge_size * merge_size)
            counts = [max(1, int((t * h * w) // divisor)) for t, h, w in grid_thw.tolist()]
            if len(counts) != num_items:
                raise RuntimeError(
                    f"Qwen3-Omni processor returned {len(counts)} grids for {num_items} visual items."
                )
            counts[-1] += visual_embeddings.shape[0] - sum(counts)

        features: List[torch.Tensor] = []
        offset = 0
        for count in counts:
            tokens = visual_embeddings[offset : offset + count]
            if tokens.numel() == 0:
                raise RuntimeError(
                    f"Qwen3-Omni visual token split failed: counts={counts}, total={visual_embeddings.shape[0]}"
                )
            features.append(self._compress_visual_tokens(tokens))
            offset += count
        return features

    def _compress_visual_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        target = int(os.environ.get("STREAMCHAT_QWEN_OMNI_VISUAL_TOKENS_PER_FRAME", "0") or "0")
        if target <= 0 or tokens.ndim != 2 or tokens.shape[0] <= target:
            return tokens
        chunks = torch.chunk(tokens, target, dim=0)
        return torch.stack([chunk.mean(dim=0) for chunk in chunks if chunk.numel() > 0], dim=0)

    def _image_processor_kwargs(self) -> Dict[str, int]:
        """Optional override for Omni visual memory token density."""
        kwargs: Dict[str, int] = {}
        raw_min_pixels = os.environ.get("STREAMCHAT_QWEN_OMNI_IMAGE_MIN_PIXELS", "").strip()
        raw_max_pixels = os.environ.get("STREAMCHAT_QWEN_OMNI_IMAGE_MAX_PIXELS", "").strip()
        if raw_min_pixels:
            kwargs["min_pixels"] = int(raw_min_pixels)
        if raw_max_pixels:
            kwargs["max_pixels"] = int(raw_max_pixels)
        return kwargs

    def load_generation_model(
        self,
        model_path: str,
        device_map: str,
        local_files_only: bool,
        loader_model_name: Optional[str] = None,
    ) -> Tuple[Any, Any, Any]:
        self._require_qwen3_omni_runtime()
        from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
        from transformers import processing_utils as _processing_utils

        tokenizer_classes = _processing_utils.MODALITY_TO_BASE_CLASS_MAPPING.get("tokenizer")
        if isinstance(tokenizer_classes, tuple) and "MistralCommonBackend" in tokenizer_classes:
            _processing_utils.MODALITY_TO_BASE_CLASS_MAPPING["tokenizer"] = tuple(
                name for name in tokenizer_classes if name != "MistralCommonBackend"
            )

        processor = Qwen3OmniMoeProcessor.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
        tokenizer = getattr(processor, "tokenizer", None) or AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            use_fast=False,
            local_files_only=local_files_only,
        )
        model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            model_path,
            local_files_only=local_files_only,
            dtype=os.environ.get("STREAMCHAT_QWEN_OMNI_DTYPE", "auto"),
            device_map=device_map,
            attn_implementation=os.environ.get("STREAMCHAT_QWEN_OMNI_ATTN", "sdpa"),
            experts_implementation=os.environ.get("STREAMCHAT_QWEN_OMNI_EXPERTS"),
            enable_audio_output=False,
            max_memory=self._load_max_memory("STREAMCHAT_QWEN_OMNI_MAX_MEMORY"),
        )
        return tokenizer, model, processor

    def load_memory_model(
        self,
        model_path: str,
        device_map: str,
        local_files_only: bool,
        loader_model_name: Optional[str] = None,
    ) -> Any:
        self._require_qwen3_omni_runtime()
        from transformers import Qwen3OmniMoeForConditionalGeneration

        return Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            model_path,
            local_files_only=local_files_only,
            dtype=os.environ.get("STREAMCHAT_QWEN_OMNI_DTYPE", "auto"),
            device_map=device_map,
            attn_implementation=os.environ.get("STREAMCHAT_QWEN_OMNI_ATTN", "sdpa"),
            experts_implementation=os.environ.get("STREAMCHAT_QWEN_OMNI_EXPERTS"),
            enable_audio_output=False,
            max_memory=self._load_max_memory("STREAMCHAT_QWEN_OMNI_MEMORY_MAX_MEMORY"),
        )

    def build_image_processor(self, model: Any, image_processor: Any) -> Any:
        return image_processor

    def encode_frames(
        self,
        frame_images: Iterable[Image.Image],
        image_processor: Any,
        model: Any,
        device: str,
    ) -> List[torch.Tensor]:
        self._require_qwen3_omni_runtime()
        frame_images = list(frame_images)
        if not frame_images:
            return []

        thinker = self._thinker(model)
        target_device = _generation_device(thinker)
        batch_size = max(1, int(os.environ.get("STREAMCHAT_QWEN_OMNI_IMAGE_BATCH", "4")))
        features: List[torch.Tensor] = []

        for start in range(0, len(frame_images), batch_size):
            batch_images = frame_images[start : start + batch_size]
            processed = image_processor.image_processor(
                images=batch_images,
                return_tensors="pt",
                **self._image_processor_kwargs(),
            )
            pixel_values = processed.get("pixel_values")
            grid_thw = processed.get("image_grid_thw")
            if pixel_values is None:
                raise RuntimeError("Qwen3-Omni image processor did not return `pixel_values`.")

            pixel_values = pixel_values.to(
                device=target_device,
                dtype=getattr(thinker.visual, "dtype", torch.bfloat16),
            )
            image_grid_thw = grid_thw.to(target_device) if grid_thw is not None else None

            with torch.no_grad():
                outputs = thinker.get_image_features(
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    return_dict=True,
                )
            visual_embeddings = getattr(outputs, "pooler_output", None)
            if visual_embeddings is None:
                raise RuntimeError("Qwen3-Omni get_image_features() returned no `pooler_output`.")
            features.extend(
                self._split_visual_tokens(
                    visual_embeddings,
                    image_grid_thw,
                    thinker,
                    len(batch_images),
                )
            )
        return features

    def encode_audio_file(
        self,
        audio_path: Path,
        processor: Any,
        model: Any,
        device: str,
    ) -> Optional[torch.Tensor]:
        self._require_qwen3_omni_runtime()
        import librosa

        sampling_rate = int(getattr(processor.feature_extractor, "sampling_rate", 16000))
        audio, _ = librosa.load(str(audio_path), sr=sampling_rate, mono=True)
        if audio.size == 0:
            return None

        audio_token = getattr(processor, "audio_token", None) or getattr(processor.tokenizer, "audio_token", None)
        if audio_token is None:
            raise RuntimeError("Qwen3-Omni processor does not expose an audio token.")
        processed = processor(
            text=f"{audio_token}",
            audio=[audio],
            return_tensors="pt",
            padding=True,
        )
        input_features = processed["input_features"]
        feature_attention_mask = processed["feature_attention_mask"]

        thinker = self._thinker(model)
        target_device = _generation_device(thinker)
        input_features = input_features.to(
            device=target_device,
            dtype=getattr(thinker.audio_tower, "dtype", torch.bfloat16),
        )
        feature_attention_mask = feature_attention_mask.to(target_device)

        with torch.no_grad():
            outputs = thinker.get_audio_features(
                input_features=input_features,
                feature_attention_mask=feature_attention_mask,
                return_dict=True,
            )
        audio_features = getattr(outputs, "last_hidden_state", None)
        if audio_features is None or audio_features.numel() == 0:
            return None
        audio_features = audio_features.reshape(-1, audio_features.shape[-1])
        stride = max(1, int(os.environ.get("STREAMCHAT_QWEN_OMNI_AUDIO_TOKEN_STRIDE", "4")))
        if stride > 1:
            audio_features = audio_features[::stride]
        return audio_features

    @staticmethod
    def _unwrap_memory_embeddings(memory: Any) -> Any:
        if isinstance(memory, dict):
            embeddings = memory.get("embeddings")
            if embeddings is None:
                embeddings = memory.get("tensor")
            return embeddings
        return memory

    def describe_audio_visual_clip(
        self,
        image_paths: List[Path],
        audio_path: Optional[Path],
        processor: Any,
        model: Any,
        prompt: str,
        max_new_tokens: int = 96,
        generation_timing: Optional[Dict[str, Any]] = None,
    ) -> str:
        self._require_qwen3_omni_runtime()
        from qwen_omni_utils import process_mm_info

        content: List[Dict[str, str]] = []
        for image_path in image_paths:
            content.append({"type": "image", "image": str(image_path)})
        audio_paths: List[Path] = []
        if audio_path is not None:
            if isinstance(audio_path, (list, tuple)):
                audio_paths = [Path(item) for item in audio_path if item is not None]
            else:
                audio_paths = [Path(audio_path)]
        for one_audio_path in audio_paths:
            content.append({"type": "audio", "audio": str(one_audio_path)})
        content.append({"type": "text", "text": prompt})
        conversation = [{"role": "user", "content": content}]

        text = processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=False,
        )
        audios, images, videos = process_mm_info(conversation, use_audio_in_video=False)
        inputs = processor(
            text=text,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=False,
        )
        target = model
        model_device = getattr(target, "device", _generation_device(self._thinker(model)))
        model_dtype = getattr(target, "dtype", None) or getattr(self._thinker(model), "dtype", torch.bfloat16)
        inputs = inputs.to(model_device).to(model_dtype)

        with torch.inference_mode():
            generated = target.generate(
                **inputs,
                thinker_return_dict_in_generate=True,
                use_audio_in_video=False,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                **{
                    key: value
                    for key, value in self._generation_token_ids(processor).items()
                    if value is not None
                },
            )
        text_ids = generated[0] if isinstance(generated, tuple) else generated
        sequences = getattr(text_ids, "sequences", text_ids)
        sequences = sequences[:, inputs["input_ids"].shape[1] :]
        decoded = processor.batch_decode(
            sequences,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return self._clean_generated_text(decoded[0]) if decoded else ""

    def generate_answer(
        self,
        prompt: str,
        model: Any,
        tokenizer: Any,
        image_embeddings: Optional[torch.Tensor],
        temperature: float,
        top_p: Optional[float],
        num_beams: int,
        max_new_tokens: int,
        generation_timing: Optional[Dict[str, float]] = None,
    ) -> str:
        self._require_qwen3_omni_runtime()
        thinker = self._thinker(model)
        device = _generation_device(thinker)
        generation_kwargs = {
            "do_sample": True if temperature > 0 else False,
            "temperature": temperature,
            "top_p": top_p,
            "num_beams": num_beams,
            "max_new_tokens": max_new_tokens,
            "use_cache": False,
            **{
                key: value
                for key, value in self._generation_token_ids(tokenizer).items()
                if value is not None
            },
        }

        def stream_generate(generate_call_kwargs: Dict[str, Any], skip_prompt: bool) -> str:
            import threading
            import time as _time

            from transformers import TextIteratorStreamer

            assert generation_timing is not None
            streamer_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
            streamer = TextIteratorStreamer(
                streamer_tokenizer,
                skip_prompt=skip_prompt,
                skip_special_tokens=True,
                timeout=600,
            )
            errors: List[BaseException] = []
            started_at = _time.time()
            generation_timing["streaming_first_token_enabled"] = True
            generation_timing["max_new_tokens"] = float(max_new_tokens)

            def worker() -> None:
                try:
                    with torch.inference_mode():
                        generate_call_kwargs["streamer"] = streamer
                        model_or_thinker = generate_call_kwargs.pop("_target_model")
                        model_or_thinker.generate(**generate_call_kwargs)
                except BaseException as exc:
                    errors.append(exc)
                    try:
                        streamer.on_finalized_text("", stream_end=True)
                    except Exception:
                        pass

            thread = threading.Thread(target=worker, daemon=True)
            thread.start()
            chunks: List[str] = []
            saw_first = False
            for text in streamer:
                if text and not saw_first:
                    generation_timing["first_token_sec"] = _time.time() - started_at
                    saw_first = True
                chunks.append(text)
            thread.join()
            generation_timing["full_generate_sec"] = _time.time() - started_at
            if not saw_first:
                generation_timing["first_token_sec"] = None
            if errors:
                raise errors[0]
            return "".join(chunks).strip()

        with torch.inference_mode():
            if image_embeddings is None:
                processor = tokenizer
                inputs = processor(
                    text=prompt,
                    return_tensors="pt",
                    padding=True,
                )
                model_device = getattr(model, "device", device)
                inputs = inputs.to(model_device)
                if generation_timing is not None:
                    generation_timing["used_inputs_embeds"] = False
                    generation_timing["text_token_count"] = float(inputs["input_ids"].shape[1])
                    response = stream_generate(
                        {
                            "_target_model": model,
                            **inputs,
                            "thinker_return_dict_in_generate": True,
                            "use_audio_in_video": False,
                            **generation_kwargs,
                        },
                        skip_prompt=True,
                    )
                    return self._clean_generated_text(response)
                generated = model.generate(
                    **inputs,
                    thinker_return_dict_in_generate=True,
                    use_audio_in_video=False,
                    **generation_kwargs,
                )
                text_ids = generated[0] if isinstance(generated, tuple) else generated
                output_ids = getattr(text_ids, "sequences", text_ids)
                output_ids = output_ids[:, inputs["input_ids"].shape[1] :]
            else:
                image_embeddings = self._unwrap_memory_embeddings(image_embeddings)
                if image_embeddings is None:
                    raise RuntimeError("Qwen3-Omni memory embeddings payload did not contain embeddings.")
                text_inputs = tokenizer(prompt, return_tensors="pt")
                input_ids = text_inputs.input_ids.to(device)
                attention_mask = text_inputs.get("attention_mask")
                if attention_mask is None:
                    attention_mask = torch.ones_like(input_ids, device=device)
                else:
                    attention_mask = attention_mask.to(device)
                text_embeddings = thinker.get_input_embeddings()(input_ids)
                image_embeddings = image_embeddings.to(device=device, dtype=text_embeddings.dtype)
                if image_embeddings.ndim == 2:
                    image_embeddings = image_embeddings.unsqueeze(0)
                inputs_embeds = torch.cat([image_embeddings, text_embeddings], dim=1)
                memory_attention = torch.ones(
                    (1, image_embeddings.shape[1]),
                    dtype=attention_mask.dtype,
                    device=device,
                )
                merged_attention = torch.cat([memory_attention, attention_mask], dim=1)
                if generation_timing is not None:
                    generation_timing["used_inputs_embeds"] = True
                    generation_timing["memory_token_count"] = float(image_embeddings.shape[1])
                    generation_timing["text_token_count"] = float(input_ids.shape[1])
                    response = stream_generate(
                        {
                            "_target_model": thinker,
                            "inputs_embeds": inputs_embeds,
                            "attention_mask": merged_attention,
                            **generation_kwargs,
                        },
                        skip_prompt=False,
                    )
                    return self._clean_generated_text(response)
                output_ids = thinker.generate(
                    inputs_embeds=inputs_embeds,
                    attention_mask=merged_attention,
                    **generation_kwargs,
                )
        return self._clean_generated_text(tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0])

    def supports_mm_start_end(self, model: Any) -> bool:
        return False


class Qwen25OmniAdapter(Qwen3OmniAdapter):
    backend_name = "qwen2_5_omni_tf"

    def _require_qwen3_omni_runtime(self) -> None:
        if importlib.util.find_spec("transformers.models.qwen2_5_omni") is None:
            raise RuntimeError(
                "Qwen2.5-Omni backend requires a Transformers runtime with "
                "`transformers.models.qwen2_5_omni`."
            )

    def load_generation_model(
        self,
        model_path: str,
        device_map: str,
        local_files_only: bool,
        loader_model_name: Optional[str] = None,
    ) -> Tuple[Any, Any, Any]:
        self._require_qwen3_omni_runtime()
        from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
        from transformers import processing_utils as _processing_utils

        tokenizer_classes = _processing_utils.MODALITY_TO_BASE_CLASS_MAPPING.get("tokenizer")
        if isinstance(tokenizer_classes, tuple) and "MistralCommonBackend" in tokenizer_classes:
            _processing_utils.MODALITY_TO_BASE_CLASS_MAPPING["tokenizer"] = tuple(
                name for name in tokenizer_classes if name != "MistralCommonBackend"
            )

        processor = Qwen2_5OmniProcessor.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
        tokenizer = getattr(processor, "tokenizer", None) or AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            use_fast=False,
            local_files_only=local_files_only,
        )
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            model_path,
            local_files_only=local_files_only,
            dtype=os.environ.get("STREAMCHAT_QWEN_OMNI_DTYPE", "auto"),
            device_map=device_map,
            attn_implementation=os.environ.get("STREAMCHAT_QWEN_OMNI_ATTN", "sdpa"),
            enable_audio_output=False,
            max_memory=self._load_max_memory("STREAMCHAT_QWEN_OMNI_MAX_MEMORY"),
        )
        return tokenizer, model, processor

    def load_memory_model(
        self,
        model_path: str,
        device_map: str,
        local_files_only: bool,
        loader_model_name: Optional[str] = None,
    ) -> Any:
        self._require_qwen3_omni_runtime()
        from transformers import Qwen2_5OmniForConditionalGeneration

        return Qwen2_5OmniForConditionalGeneration.from_pretrained(
            model_path,
            local_files_only=local_files_only,
            dtype=os.environ.get("STREAMCHAT_QWEN_OMNI_DTYPE", "auto"),
            device_map=device_map,
            attn_implementation=os.environ.get("STREAMCHAT_QWEN_OMNI_ATTN", "sdpa"),
            enable_audio_output=False,
            max_memory=self._load_max_memory("STREAMCHAT_QWEN_OMNI_MEMORY_MAX_MEMORY"),
        )

    def _is_thinking_checkpoint(self) -> bool:
        return "thinking" in str(getattr(self, "_model_path", "")).lower()

    def _strip_instruct_empty_think_prompt(self, prompt: str) -> str:
        if self._is_thinking_checkpoint():
            return prompt
        if os.environ.get("STREAMCHAT_QWEN_OMNI_STRIP_EMPTY_THINK", "1").strip() == "0":
            return prompt
        replacements = (
            ("<|im_start|>assistant\n<think>\n\n</think>\n\n", "<|im_start|>assistant\n"),
            ("<|im_start|>assistant\n<think>\r\n\r\n</think>\r\n\r\n", "<|im_start|>assistant\n"),
            ("<think>\n\n</think>\n\n", ""),
            ("<think>\r\n\r\n</think>\r\n\r\n", ""),
        )
        cleaned = prompt
        for old_text, new_text in replacements:
            cleaned = cleaned.replace(old_text, new_text)
        return cleaned

    @staticmethod
    def _unwrap_memory_embeddings(memory: Any) -> Any:
        if isinstance(memory, dict):
            embeddings = memory.get("embeddings")
            if embeddings is None:
                embeddings = memory.get("tensor")
            return embeddings
        return memory

    def describe_audio_visual_clip(
        self,
        image_paths: List[Path],
        audio_path: Optional[Path],
        processor: Any,
        model: Any,
        prompt: str,
        max_new_tokens: int = 96,
        generation_timing: Optional[Dict[str, Any]] = None,
    ) -> str:
        self._require_qwen3_omni_runtime()
        from qwen_omni_utils import process_mm_info

        content: List[Dict[str, str]] = []
        for image_path in image_paths:
            content.append({"type": "image", "image": str(image_path)})
        audio_paths: List[Path] = []
        if audio_path is not None:
            if isinstance(audio_path, (list, tuple)):
                audio_paths = [Path(item) for item in audio_path if item is not None]
            else:
                audio_paths = [Path(audio_path)]
        for one_audio_path in audio_paths:
            content.append({"type": "audio", "audio": str(one_audio_path)})
        content.append({"type": "text", "text": prompt})
        conversation = [{"role": "user", "content": content}]

        text = processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=False,
        )
        audios, images, videos = process_mm_info(conversation, use_audio_in_video=False)
        inputs = processor(
            text=text,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=False,
        )
        target = model
        model_device = getattr(target, "device", _generation_device(self._thinker(model)))
        model_dtype = getattr(target, "dtype", None) or getattr(self._thinker(model), "dtype", torch.bfloat16)
        inputs = inputs.to(model_device).to(model_dtype)

        with torch.inference_mode():
            generated = target.generate(
                **inputs,
                generation_mode="text",
                thinker_max_new_tokens=max_new_tokens,
                use_audio_in_video=False,
                do_sample=False,
                **{
                    key: value
                    for key, value in self._generation_token_ids(processor).items()
                    if value is not None
                },
            )
        output_ids = generated[:, inputs["input_ids"].shape[1] :]
        decoded = processor.batch_decode(
            output_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return self._clean_generated_text(decoded[0]) if decoded else ""

    def generate_answer(
        self,
        prompt: str,
        model: Any,
        tokenizer: Any,
        image_embeddings: Optional[torch.Tensor],
        temperature: float,
        top_p: Optional[float],
        num_beams: int,
        max_new_tokens: int,
        generation_timing: Optional[Dict[str, float]] = None,
    ) -> str:
        prompt = self._strip_instruct_empty_think_prompt(prompt)
        image_embeddings = self._unwrap_memory_embeddings(image_embeddings)
        thinker = self._thinker(model)
        device = _generation_device(thinker)
        token_ids = {
            key: value
            for key, value in self._generation_token_ids(tokenizer).items()
            if value is not None
        }
        generation_kwargs = {
            "do_sample": True if temperature > 0 else False,
            "temperature": temperature,
            "top_p": top_p,
            "num_beams": num_beams,
            "max_new_tokens": max_new_tokens,
            "use_cache": False,
            **token_ids,
        }

        raw_repetition_penalty = (
            os.environ.get("STREAMCHAT_QWEN_OMNI_HF_REPETITION_PENALTY")
            or os.environ.get("STREAMCHAT_QWEN_OMNI_REPETITION_PENALTY", "")
        ).strip()
        if raw_repetition_penalty:
            generation_kwargs["repetition_penalty"] = float(raw_repetition_penalty)
        raw_no_repeat_ngram = (
            os.environ.get("STREAMCHAT_QWEN_OMNI_HF_NO_REPEAT_NGRAM_SIZE")
            or os.environ.get("STREAMCHAT_QWEN_OMNI_NO_REPEAT_NGRAM_SIZE", "")
        ).strip()
        if raw_no_repeat_ngram:
            generation_kwargs["no_repeat_ngram_size"] = int(raw_no_repeat_ngram)

        def stream_generate(generate_call_kwargs: Dict[str, Any], skip_prompt: bool) -> str:
            import threading
            import time as _time

            from transformers import TextIteratorStreamer

            assert generation_timing is not None
            streamer = TextIteratorStreamer(
                tokenizer,
                skip_prompt=skip_prompt,
                skip_special_tokens=True,
                timeout=600,
            )
            errors: List[BaseException] = []
            started_at = _time.time()
            generation_timing["streaming_first_token_enabled"] = True
            generation_timing["max_new_tokens"] = float(max_new_tokens)

            def worker() -> None:
                try:
                    with torch.inference_mode():
                        generate_call_kwargs["streamer"] = streamer
                        target_model = generate_call_kwargs.pop("_target_model")
                        target_model.generate(**generate_call_kwargs)
                except BaseException as exc:
                    errors.append(exc)
                    try:
                        streamer.on_finalized_text("", stream_end=True)
                    except Exception:
                        pass

            thread = threading.Thread(target=worker, daemon=True)
            thread.start()
            chunks: List[str] = []
            saw_first = False
            for chunk in streamer:
                if chunk and not saw_first:
                    generation_timing["first_token_sec"] = _time.time() - started_at
                    saw_first = True
                chunks.append(chunk)
            thread.join()
            generation_timing["full_generate_sec"] = _time.time() - started_at
            if not saw_first:
                generation_timing["first_token_sec"] = None
            if errors:
                raise errors[0]
            return "".join(chunks).strip()

        with torch.inference_mode():
            if image_embeddings is None:
                inputs = tokenizer(
                    text=prompt,
                    return_tensors="pt",
                    padding=True,
                )
                model_device = getattr(model, "device", device)
                inputs = inputs.to(model_device)
                if generation_timing is not None:
                    generation_timing["used_inputs_embeds"] = False
                    generation_timing["text_token_count"] = float(inputs["input_ids"].shape[1])
                    response = stream_generate(
                        {
                            "_target_model": model,
                            **inputs,
                            "generation_mode": "text",
                            "thinker_max_new_tokens": max_new_tokens,
                            "use_audio_in_video": False,
                            "do_sample": generation_kwargs["do_sample"],
                            "temperature": generation_kwargs["temperature"],
                            "top_p": generation_kwargs["top_p"],
                            "num_beams": generation_kwargs["num_beams"],
                            "use_cache": generation_kwargs["use_cache"],
                            **token_ids,
                        },
                        skip_prompt=True,
                    )
                    return self._clean_generated_text(response)
                generated = model.generate(
                    **inputs,
                    generation_mode="text",
                    thinker_max_new_tokens=max_new_tokens,
                    use_audio_in_video=False,
                    do_sample=generation_kwargs["do_sample"],
                    temperature=generation_kwargs["temperature"],
                    top_p=generation_kwargs["top_p"],
                    num_beams=generation_kwargs["num_beams"],
                    use_cache=generation_kwargs["use_cache"],
                    **token_ids,
                )
                output_ids = generated[:, inputs["input_ids"].shape[1] :]
            else:
                text_inputs = tokenizer(prompt, return_tensors="pt")
                input_ids = text_inputs.input_ids.to(device)
                attention_mask = text_inputs.get("attention_mask")
                if attention_mask is None:
                    attention_mask = torch.ones_like(input_ids, device=device)
                else:
                    attention_mask = attention_mask.to(device)
                text_embeddings = thinker.get_input_embeddings()(input_ids)
                image_embeddings = image_embeddings.to(device=device, dtype=text_embeddings.dtype)
                if image_embeddings.ndim == 2:
                    image_embeddings = image_embeddings.unsqueeze(0)
                inputs_embeds = torch.cat([image_embeddings, text_embeddings], dim=1)
                memory_attention = torch.ones(
                    (1, image_embeddings.shape[1]),
                    dtype=attention_mask.dtype,
                    device=device,
                )
                merged_attention = torch.cat([memory_attention, attention_mask], dim=1)
                if generation_timing is not None:
                    generation_timing["used_inputs_embeds"] = True
                    generation_timing["memory_token_count"] = float(image_embeddings.shape[1])
                    generation_timing["text_token_count"] = float(input_ids.shape[1])
                    response = stream_generate(
                        {
                            "_target_model": thinker,
                            "inputs_embeds": inputs_embeds,
                            "attention_mask": merged_attention,
                            **generation_kwargs,
                        },
                        skip_prompt=False,
                    )
                    return self._clean_generated_text(response)
                output_ids = thinker.generate(
                    inputs_embeds=inputs_embeds,
                    attention_mask=merged_attention,
                    **generation_kwargs,
                )
        return self._clean_generated_text(tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0])


class Qwen3OmniVLLMModel:
    def __init__(self, hf_model: Any, vllm_engine: Any):
        self.hf_model = hf_model
        self.vllm_engine = vllm_engine

    def __getattr__(self, name: str) -> Any:
        if self.hf_model is None:
            raise AttributeError(name)
        return getattr(self.hf_model, name)


class Qwen3OmniVLLMAdapter(Qwen3OmniAdapter):
    backend_name = "qwen3_omni"

    def _load_limit_mm_per_prompt(self) -> Dict[str, int]:
        raw = os.environ.get("STREAMCHAT_QWEN_OMNI_VLLM_LIMIT_MM_PER_PROMPT", "").strip()
        if raw:
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                raise RuntimeError("STREAMCHAT_QWEN_OMNI_VLLM_LIMIT_MM_PER_PROMPT must be a JSON object.")
            return {str(key): int(value) for key, value in payload.items()}
        return {"image": 3, "video": 3, "audio": 3}

    def _sampling_params(
        self,
        temperature: float,
        top_p: Optional[float],
        max_new_tokens: int,
    ) -> Any:
        from vllm import SamplingParams

        kwargs: Dict[str, Any] = {
            "temperature": temperature,
            "max_tokens": max_new_tokens,
        }
        if top_p is not None:
            kwargs["top_p"] = top_p
        else:
            kwargs["top_p"] = float(os.environ.get("STREAMCHAT_QWEN_OMNI_VLLM_TOP_P", "0.95"))
        raw_top_k = os.environ.get("STREAMCHAT_QWEN_OMNI_VLLM_TOP_K", "20").strip()
        if raw_top_k:
            kwargs["top_k"] = int(raw_top_k)
        raw_repetition_penalty = os.environ.get("STREAMCHAT_QWEN_OMNI_VLLM_REPETITION_PENALTY", "").strip()
        if raw_repetition_penalty:
            kwargs["repetition_penalty"] = float(raw_repetition_penalty)
        raw_stop = os.environ.get("STREAMCHAT_QWEN_OMNI_VLLM_STOP", "").strip()
        if raw_stop:
            kwargs["stop"] = [item for item in raw_stop.split("||") if item]
        return SamplingParams(**kwargs)

    @staticmethod
    def _vllm_first_token_latency(outputs: Any) -> Optional[float]:
        request_output = outputs[0] if outputs else None
        metrics = getattr(request_output, "metrics", None)
        value = getattr(metrics, "first_token_latency", None)
        if isinstance(value, (int, float)) and value >= 0:
            return float(value)
        return None

    @staticmethod
    def _set_vllm_generation_timing(
        generation_timing: Optional[Dict[str, float]],
        *,
        max_new_tokens: int,
        used_inputs_embeds: bool,
        first_token_sec: Optional[float],
        full_generate_sec: float,
        memory_token_count: Optional[int] = None,
        text_token_count: Optional[int] = None,
    ) -> None:
        if generation_timing is None:
            return
        generation_timing["streaming_first_token_enabled"] = False
        generation_timing["vllm_metrics_first_token_enabled"] = first_token_sec is not None
        generation_timing["max_new_tokens"] = float(max_new_tokens)
        generation_timing["used_inputs_embeds"] = bool(used_inputs_embeds)
        if memory_token_count is not None:
            generation_timing["memory_token_count"] = float(memory_token_count)
        if text_token_count is not None:
            generation_timing["text_token_count"] = float(text_token_count)
        generation_timing["first_token_sec"] = first_token_sec
        generation_timing["full_generate_sec"] = float(full_generate_sec)

    def _compress_memory_prompt_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        max_tokens = int(os.environ.get("STREAMCHAT_QWEN_OMNI_VLLM_MAX_MEMORY_PROMPT_TOKENS", "8192") or "0")
        if max_tokens <= 0 or embeddings.ndim != 3 or embeddings.shape[1] <= max_tokens:
            return embeddings
        chunks = torch.chunk(embeddings, max_tokens, dim=1)
        return torch.cat([chunk.mean(dim=1, keepdim=True) for chunk in chunks if chunk.numel() > 0], dim=1)

    def _compress_memory_modalities(
        self,
        modalities: Optional[Any],
        raw_memory_len: int,
    ) -> Optional[List[Dict[str, Any]]]:
        max_tokens = int(os.environ.get("STREAMCHAT_QWEN_OMNI_VLLM_MAX_MEMORY_PROMPT_TOKENS", "8192") or "0")
        if modalities is None or max_tokens <= 0 or raw_memory_len <= max_tokens:
            return modalities

        raw_labels: List[str] = []
        if isinstance(modalities, str):
            raw_labels = [modalities] * raw_memory_len
        elif isinstance(modalities, (list, tuple)) and modalities and isinstance(modalities[0], dict):
            for span in modalities:
                modality = str(span.get("modality", "video"))
                length = int(span.get("length", span.get("tokens", 0)) or 0)
                if length <= 0:
                    start = int(span.get("start", 0) or 0)
                    end = int(span.get("end", start) or start)
                    length = max(0, end - start)
                raw_labels.extend([modality] * length)
        else:
            raw_labels = [str(modality) for modality in modalities]

        if len(raw_labels) < raw_memory_len:
            raw_labels.extend(["video"] * (raw_memory_len - len(raw_labels)))
        raw_labels = raw_labels[:raw_memory_len]

        compressed_labels: List[str] = []
        for chunk in torch.chunk(torch.arange(raw_memory_len), max_tokens, dim=0):
            if chunk.numel() == 0:
                continue
            counts: Dict[str, int] = {}
            for idx in chunk.tolist():
                label = raw_labels[int(idx)]
                counts[label] = counts.get(label, 0) + 1
            compressed_labels.append(max(counts.items(), key=lambda item: item[1])[0])

        spans: List[Dict[str, Any]] = []
        for label in compressed_labels:
            if spans and spans[-1]["modality"] == label:
                spans[-1]["length"] += 1
            else:
                spans.append({"modality": label, "length": 1})
        return spans

    def _soft_memory_mrope_grid_shape(self, memory_len: int) -> Tuple[int, int]:
        raw_grid_h = os.environ.get("STREAMCHAT_QWEN_OMNI_VLLM_MEMORY_MROPE_GRID_H", "").strip()
        raw_grid_w = os.environ.get("STREAMCHAT_QWEN_OMNI_VLLM_MEMORY_MROPE_GRID_W", "").strip()
        if raw_grid_h or raw_grid_w:
            grid_h = int(raw_grid_h or "0")
            grid_w = int(raw_grid_w or "0")
            if grid_h > 0 and grid_w > 0:
                return grid_h, grid_w

        tokens_per_time = int(
            os.environ.get("STREAMCHAT_QWEN_OMNI_VLLM_MEMORY_MROPE_TOKENS_PER_TIME", "256") or "256"
        )
        tokens_per_time = max(1, min(tokens_per_time, max(1, memory_len)))
        grid_h = max(1, int(math.floor(math.sqrt(tokens_per_time))))
        grid_w = max(1, int(math.ceil(tokens_per_time / grid_h)))
        return grid_h, grid_w

    @staticmethod
    def _find_token_subsequence(tokens: List[int], pattern: List[int]) -> int:
        if not pattern or len(pattern) > len(tokens):
            return -1
        last_start = len(tokens) - len(pattern)
        for start in range(last_start + 1):
            if tokens[start : start + len(pattern)] == pattern:
                return start
        return -1

    @staticmethod
    def _tokenize_no_special(tokenizer: Any, text: str, device: torch.device) -> torch.Tensor:
        if not text:
            return torch.empty((1, 0), dtype=torch.long, device=device)
        try:
            inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False)
        except TypeError:
            inputs = tokenizer(text, return_tensors="pt")
        return inputs.input_ids.to(device)

    @staticmethod
    def _unwrap_memory_embeddings(memory: Any) -> Tuple[Any, Optional[Any]]:
        if isinstance(memory, dict):
            embeddings = memory.get("embeddings")
            if embeddings is None:
                embeddings = memory.get("tensor")
            modalities = memory.get("modalities")
            if modalities is None:
                modalities = memory.get("modality_spans")
            return embeddings, modalities
        return memory, None

    @staticmethod
    def _qwen_omni_special_token_id(tokenizer: Any, hf_model: Any, modality: str) -> Tuple[int, str]:
        modality = modality.strip().lower()
        token_names = {
            "image": ("image_token_id", "image_token", "<|image_pad|>"),
            "video": ("video_token_id", "video_token", "<|video_pad|>"),
            "audio": ("audio_token_id", "audio_token", "<|audio_pad|>"),
        }
        if modality not in token_names:
            raise RuntimeError(
                "STREAMCHAT_QWEN_OMNI_VLLM_MEMORY_PLACEHOLDER_MODALITY must be one of: "
                "image, video, audio."
            )

        token_id_attr, special_map_key, fallback_token = token_names[modality]
        candidate_id = getattr(tokenizer, token_id_attr, None)
        if candidate_id is None:
            for config in (
                getattr(hf_model, "config", None),
                getattr(getattr(hf_model, "config", None), "thinker_config", None),
                getattr(getattr(hf_model, "config", None), "text_config", None),
            ):
                if config is not None:
                    candidate_id = getattr(config, token_id_attr, None)
                    if candidate_id is not None:
                        break

        special_map = getattr(tokenizer, "special_tokens_map", {}) or {}
        candidate_token = special_map.get(special_map_key, fallback_token)
        if candidate_id is None and hasattr(tokenizer, "convert_tokens_to_ids"):
            candidate_id = tokenizer.convert_tokens_to_ids(candidate_token)
            if candidate_id is None:
                candidate_id = tokenizer.convert_tokens_to_ids(fallback_token)

        if candidate_id is None and hasattr(tokenizer, "encode"):
            encoded = tokenizer.encode(candidate_token, add_special_tokens=False)
            if len(encoded) == 1:
                candidate_id = encoded[0]

        if candidate_id is None:
            raise RuntimeError(f"Could not resolve Qwen3-Omni {modality} placeholder token id.")

        token_id = int(candidate_id)
        token_text = candidate_token
        if hasattr(tokenizer, "convert_ids_to_tokens"):
            converted = tokenizer.convert_ids_to_tokens(token_id)
            if converted is not None:
                token_text = str(converted)
        return token_id, token_text

    @staticmethod
    def _vllm_bookkeeping_token_id(tokenizer: Any) -> Tuple[int, str]:
        raw_token_id = os.environ.get("STREAMCHAT_QWEN_OMNI_VLLM_BOOKKEEPING_TOKEN_ID", "").strip()
        if raw_token_id:
            token_id = int(raw_token_id)
        elif getattr(tokenizer, "pad_token_id", None) is not None:
            token_id = int(tokenizer.pad_token_id)
        elif getattr(tokenizer, "eos_token_id", None) is not None:
            token_id = int(tokenizer.eos_token_id)
        else:
            token_id = 0

        token_text = str(token_id)
        if hasattr(tokenizer, "convert_ids_to_tokens"):
            converted = tokenizer.convert_ids_to_tokens(token_id)
            if converted is not None:
                token_text = str(converted)
        return token_id, token_text

    def _normalize_memory_modality_spans(
        self,
        memory_len: int,
        modalities: Optional[Any],
    ) -> List[Dict[str, Any]]:
        default_modality = os.environ.get(
            "STREAMCHAT_QWEN_OMNI_VLLM_MEMORY_PLACEHOLDER_MODALITY",
            "video",
        ).strip().lower()
        spans: List[Dict[str, Any]] = []
        if memory_len <= 0:
            return spans

        if modalities is None:
            spans = [{"modality": default_modality, "length": memory_len}]
        elif isinstance(modalities, str):
            spans = [{"modality": modalities.strip().lower(), "length": memory_len}]
        elif isinstance(modalities, (list, tuple)) and modalities and isinstance(modalities[0], dict):
            for span in modalities:
                modality = str(span.get("modality", default_modality)).strip().lower()
                length = int(span.get("length", span.get("tokens", 0)) or 0)
                if length <= 0:
                    start = int(span.get("start", 0) or 0)
                    end = int(span.get("end", start) or start)
                    length = max(0, end - start)
                if length > 0:
                    spans.append({"modality": modality, "length": length})
        else:
            for modality in modalities:
                spans.append({"modality": str(modality).strip().lower(), "length": 1})

        normalized: List[Dict[str, Any]] = []
        total = 0
        for span in spans:
            if total >= memory_len:
                break
            modality = span["modality"] or default_modality
            length = max(0, min(int(span["length"]), memory_len - total))
            if length <= 0:
                continue
            if normalized and normalized[-1]["modality"] == modality:
                normalized[-1]["length"] += length
            else:
                normalized.append({"modality": modality, "length": length})
            total += length
        if total < memory_len:
            if normalized and normalized[-1]["modality"] == default_modality:
                normalized[-1]["length"] += memory_len - total
            else:
                normalized.append({"modality": default_modality, "length": memory_len - total})
        return normalized

    def _build_memory_bookkeeping_token_ids(
        self,
        tokenizer: Any,
        hf_model: Any,
        memory_len: int,
        modalities: Optional[Any],
    ) -> Tuple[List[int], str, str]:
        spans = self._normalize_memory_modality_spans(memory_len, modalities)
        resolved: Dict[str, Tuple[int, str]] = {}
        for span in spans:
            modality = span["modality"]
            if modality not in resolved:
                resolved[modality] = self._qwen_omni_special_token_id(tokenizer, hf_model, modality)

        memory_token_ids: List[int] = []
        memory_token_summary_parts: List[str] = []
        for span in spans:
            modality = span["modality"]
            token_id, token_text = resolved[modality]
            length = int(span["length"])
            memory_token_ids.extend([int(token_id)] * length)
            memory_token_summary_parts.append(f"{modality}:{token_id}:{token_text}x{length}")

        hf_summary = ",".join(
            f"{modality}:{token_text}" for modality, (_, token_text) in sorted(resolved.items())
        )
        bookkeeping_summary = ",".join(memory_token_summary_parts)
        return memory_token_ids[:memory_len], hf_summary, bookkeeping_summary

    def _build_soft_memory_segment_positions(
        self,
        modality: str,
        length: int,
        start_position: int,
    ) -> torch.Tensor:
        if length <= 0:
            return torch.empty((3, 0), dtype=torch.long)
        if modality == "audio":
            return torch.arange(length, dtype=torch.long).unsqueeze(0).expand(3, -1) + start_position

        grid_h, grid_w = self._soft_memory_mrope_grid_shape(length)
        time_stride = int(os.environ.get("STREAMCHAT_QWEN_OMNI_VLLM_MEMORY_MROPE_TIME_STRIDE", "1") or "1")
        time_stride = max(1, time_stride)
        memory_index = torch.arange(length, dtype=torch.long)
        grid_area = grid_h * grid_w
        memory_t = (memory_index // grid_area) * time_stride
        memory_rem = memory_index % grid_area
        memory_h = memory_rem // grid_w
        memory_w = memory_rem % grid_w
        return torch.stack((memory_t, memory_h, memory_w), dim=0) + start_position

    def _summarize_memory_modalities(self, memory_len: int, modalities: Optional[Any]) -> str:
        spans = self._normalize_memory_modality_spans(memory_len, modalities)
        return ",".join(f"{span['modality']}:{span['length']}" for span in spans)

    def _build_soft_memory_mrope_positions(
        self,
        memory_len: int,
        text_len: int,
        text_prefix_len: int = 0,
        modalities: Optional[Any] = None,
    ) -> Tuple[torch.Tensor, int]:
        if memory_len <= 0:
            positions = torch.arange(text_len, dtype=torch.long).unsqueeze(0).expand(3, -1)
            return positions, 0

        mrope_mode = os.environ.get("STREAMCHAT_QWEN_OMNI_VLLM_MEMORY_MROPE_MODE", "linear").strip().lower()
        if mrope_mode in {"linear", "text"}:
            total_len = memory_len + text_len
            positions = torch.arange(total_len, dtype=torch.long).unsqueeze(0).expand(3, -1)
            return positions, 0

        text_prefix_len = max(0, min(int(text_prefix_len), text_len))
        text_suffix_len = text_len - text_prefix_len
        if text_prefix_len > 0:
            prefix_positions = torch.arange(text_prefix_len, dtype=torch.long).unsqueeze(0).expand(3, -1)
        else:
            prefix_positions = torch.empty((3, 0), dtype=torch.long)

        memory_segments: List[torch.Tensor] = []
        next_position = text_prefix_len
        for span in self._normalize_memory_modality_spans(memory_len, modalities):
            segment = self._build_soft_memory_segment_positions(
                span["modality"],
                int(span["length"]),
                next_position,
            )
            if segment.numel() > 0:
                memory_segments.append(segment)
                next_position = int(segment.max().item()) + 1

        memory_positions = torch.cat(memory_segments, dim=1) if memory_segments else torch.empty((3, 0), dtype=torch.long)
        if memory_positions.shape[1] < memory_len:
            pad_len = memory_len - memory_positions.shape[1]
            pad_positions = torch.arange(pad_len, dtype=torch.long).unsqueeze(0).expand(3, -1) + next_position
            memory_positions = torch.cat((memory_positions, pad_positions), dim=1)
        elif memory_positions.shape[1] > memory_len:
            memory_positions = memory_positions[:, :memory_len]

        text_start = int(memory_positions.max().item()) + 1
        if text_suffix_len > 0:
            suffix_positions = (
                torch.arange(text_suffix_len, dtype=torch.long).unsqueeze(0).expand(3, -1)
                + text_start
            )
        else:
            suffix_positions = torch.empty((3, 0), dtype=torch.long)
        positions = torch.cat((prefix_positions, memory_positions, suffix_positions), dim=1)
        position_delta = int(positions.max().item()) + 1 - (memory_len + text_len)
        return positions, position_delta

    def _is_thinking_checkpoint(self) -> bool:
        return "thinking" in str(getattr(self, "_model_path", "")).lower()

    def _strip_instruct_empty_think_prompt(self, prompt: str) -> str:
        if self._is_thinking_checkpoint():
            return prompt
        if os.environ.get("STREAMCHAT_QWEN_OMNI_STRIP_EMPTY_THINK", "1").strip() == "0":
            return prompt
        replacements = (
            ("<|im_start|>assistant\n<think>\n\n</think>\n\n", "<|im_start|>assistant\n"),
            ("<|im_start|>assistant\n<think>\r\n\r\n</think>\r\n\r\n", "<|im_start|>assistant\n"),
            ("<think>\n\n</think>\n\n", ""),
            ("<think>\r\n\r\n</think>\r\n\r\n", ""),
        )
        cleaned = prompt
        for old_text, new_text in replacements:
            cleaned = cleaned.replace(old_text, new_text)
        return cleaned

    def _is_degenerate_generation(self, text: str) -> bool:
        import re

        stripped = str(text or "").strip()
        if not stripped:
            return True
        if re.search(r"(.)\1{30,}", stripped):
            return True
        if re.search(r"([A-Za-z]{2,8})\1{8,}", stripped):
            return True
        return False

    def _validate_prompt_embedding_payload(
        self,
        prompt_embeds: torch.Tensor,
        prompt_token_ids: List[int],
        prompt_mrope_positions: torch.Tensor,
    ) -> None:
        prompt_len = int(prompt_embeds.shape[0])
        token_len = len(prompt_token_ids)
        mrope_len = int(prompt_mrope_positions.shape[1]) if prompt_mrope_positions.ndim == 2 else -1
        if prompt_len != token_len or prompt_len != mrope_len:
            raise RuntimeError(
                "Qwen3-Omni prompt embedding injection length mismatch: "
                f"prompt_embeds={prompt_len}, prompt_token_ids={token_len}, mrope_positions={mrope_len}"
            )
        if not torch.isfinite(prompt_embeds).all():
            raise RuntimeError("Qwen3-Omni prompt embedding injection contains NaN or Inf values.")

    def _memory_insert_token_offset(
        self,
        prompt: str,
        tokenizer: Any,
        insert_text: str,
        device: torch.device,
    ) -> Tuple[torch.Tensor, int, str, int]:
        mode = os.environ.get("STREAMCHAT_QWEN_OMNI_VLLM_INSERT_MODE", "user_prefix").strip().lower()
        if mode not in {"user_prefix", "marker", "prefix"}:
            raise RuntimeError(
                "STREAMCHAT_QWEN_OMNI_VLLM_INSERT_MODE must be one of: user_prefix, marker, prefix"
            )

        if mode == "prefix":
            input_ids = self._tokenize_no_special(tokenizer, prompt, device)
            return input_ids, 0, "prefix", 0

        if mode == "marker":
            insert_char_offset = prompt.rfind(insert_text)
            if insert_char_offset >= 0:
                insert_char_end = insert_char_offset + len(insert_text)
                prefix_ids = self._tokenize_no_special(tokenizer, prompt[:insert_char_end], device)
                suffix_ids = self._tokenize_no_special(tokenizer, prompt[insert_char_end:], device)
                input_ids = torch.cat([prefix_ids, suffix_ids], dim=1)
                return input_ids, int(prefix_ids.shape[1]), "marker", insert_char_offset
            input_ids = self._tokenize_no_special(tokenizer, prompt, device)
            return input_ids, 0, "marker_missing_prefix", -1

        # ReKV-style default: memory is a visual/audio prefix inside the user turn,
        # before natural-language memory summaries and the current question.
        user_marker = "<|im_start|>user\n"
        insert_char_offset = prompt.find(user_marker)
        if insert_char_offset >= 0:
            insert_char_end = insert_char_offset + len(user_marker)
            prefix_ids = self._tokenize_no_special(tokenizer, prompt[:insert_char_end], device)
            suffix_ids = self._tokenize_no_special(tokenizer, prompt[insert_char_end:], device)
            input_ids = torch.cat([prefix_ids, suffix_ids], dim=1)
            return input_ids, int(prefix_ids.shape[1]), "user_prefix", insert_char_offset

        user_marker = "<|im_start|>user"
        insert_char_offset = prompt.find(user_marker)
        if insert_char_offset >= 0:
            insert_char_end = insert_char_offset + len(user_marker)
            prefix_ids = self._tokenize_no_special(tokenizer, prompt[:insert_char_end], device)
            suffix_ids = self._tokenize_no_special(tokenizer, prompt[insert_char_end:], device)
            input_ids = torch.cat([prefix_ids, suffix_ids], dim=1)
            return input_ids, int(prefix_ids.shape[1]), "user_prefix_no_newline", insert_char_offset

        input_ids = self._tokenize_no_special(tokenizer, prompt, device)
        return input_ids, 0, "user_prefix_missing_prefix", -1

    def load_generation_model(
        self,
        model_path: str,
        device_map: str,
        local_files_only: bool,
        loader_model_name: Optional[str] = None,
    ) -> Tuple[Any, Any, Any]:
        self._model_path = model_path
        os.environ.setdefault("VLLM_USE_V1", "0")
        self._require_qwen3_omni_runtime()
        from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
        from transformers import processing_utils as _processing_utils

        tokenizer_classes = _processing_utils.MODALITY_TO_BASE_CLASS_MAPPING.get("tokenizer")
        if isinstance(tokenizer_classes, tuple) and "MistralCommonBackend" in tokenizer_classes:
            _processing_utils.MODALITY_TO_BASE_CLASS_MAPPING["tokenizer"] = tuple(
                name for name in tokenizer_classes if name != "MistralCommonBackend"
            )

        processor = Qwen3OmniMoeProcessor.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
        tokenizer = getattr(processor, "tokenizer", None) or AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            use_fast=False,
            local_files_only=local_files_only,
        )

        try:
            from vllm import LLM
        except ImportError as exc:
            raise RuntimeError(
                "Qwen3-Omni vLLM backend requires `vllm` in the active environment. "
                "Use --model-backend qwen3_omni_tf to run the Transformers path."
            ) from exc

        tensor_parallel_size = int(
            os.environ.get(
                "STREAMCHAT_QWEN_OMNI_VLLM_TENSOR_PARALLEL_SIZE",
                str(max(1, torch.cuda.device_count())),
            )
        )
        vllm_kwargs: Dict[str, Any] = {
            "model": model_path,
            "trust_remote_code": True,
            "tensor_parallel_size": tensor_parallel_size,
            "limit_mm_per_prompt": self._load_limit_mm_per_prompt(),
            "max_num_seqs": int(os.environ.get("STREAMCHAT_QWEN_OMNI_VLLM_MAX_NUM_SEQS", "8")),
            "max_model_len": int(os.environ.get("STREAMCHAT_QWEN_OMNI_VLLM_MAX_MODEL_LEN", "32768")),
            "enable_prompt_embeds": True,
            "seed": int(os.environ.get("STREAMCHAT_QWEN_OMNI_VLLM_SEED", "1234")),
        }
        raw_gpu_memory_utilization = os.environ.get("STREAMCHAT_QWEN_OMNI_VLLM_GPU_MEMORY_UTILIZATION", "").strip()
        if raw_gpu_memory_utilization:
            vllm_kwargs["gpu_memory_utilization"] = float(raw_gpu_memory_utilization)
        vllm_engine = LLM(**vllm_kwargs)
        if os.environ.get("STREAMCHAT_QWEN_OMNI_SKIP_HF_ENCODER", "").strip() == "1":
            print("Skip qwen3_omni HF encoder model; using raw vLLM multimodal inputs only.")
            return tokenizer, Qwen3OmniVLLMModel(hf_model=None, vllm_engine=vllm_engine), processor
        print(f"Initialize qwen3_omni HF encoder model on device_map={device_map}: {model_path}")
        hf_model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            model_path,
            local_files_only=local_files_only,
            dtype=os.environ.get("STREAMCHAT_QWEN_OMNI_DTYPE", "auto"),
            device_map=device_map,
            attn_implementation=os.environ.get("STREAMCHAT_QWEN_OMNI_ATTN", "sdpa"),
            experts_implementation=os.environ.get("STREAMCHAT_QWEN_OMNI_EXPERTS"),
            enable_audio_output=False,
            max_memory=self._load_max_memory("STREAMCHAT_QWEN_OMNI_MAX_MEMORY"),
        )
        return tokenizer, Qwen3OmniVLLMModel(hf_model=hf_model, vllm_engine=vllm_engine), processor

    def encode_frames(
        self,
        frame_images: Iterable[Image.Image],
        image_processor: Any,
        model: Any,
        device: str,
    ) -> List[torch.Tensor]:
        return super().encode_frames(frame_images, image_processor, getattr(model, "hf_model", model), device)

    def encode_audio_file(
        self,
        audio_path: Path,
        processor: Any,
        model: Any,
        device: str,
    ) -> Optional[torch.Tensor]:
        return super().encode_audio_file(audio_path, processor, getattr(model, "hf_model", model), device)

    def describe_audio_visual_clip(
        self,
        image_paths: List[Path],
        audio_path: Optional[Any],
        processor: Any,
        model: Any,
        prompt: str,
        max_new_tokens: int = 96,
        generation_timing: Optional[Dict[str, Any]] = None,
    ) -> str:
        from qwen_omni_utils import process_mm_info

        content: List[Dict[str, str]] = []
        for image_path in image_paths:
            content.append({"type": "image", "image": str(image_path)})
        use_audio_description = os.environ.get("STREAMCHAT_QWEN_OMNI_VLLM_DESC_AUDIO", "1").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        audio_paths: List[Path] = []
        if audio_path is not None:
            if isinstance(audio_path, (list, tuple)):
                audio_paths = [Path(item) for item in audio_path if item is not None]
            else:
                audio_paths = [Path(audio_path)]
        if use_audio_description:
            for one_audio_path in audio_paths:
                content.append({"type": "audio", "audio": str(one_audio_path)})
        content.append({"type": "text", "text": prompt})
        conversation = [{"role": "user", "content": content}]

        text = processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=False,
        )
        audios, images, videos = process_mm_info(conversation, use_audio_in_video=False)
        inputs: Dict[str, Any] = {
            "prompt": text,
            "multi_modal_data": {},
            "mm_processor_kwargs": {"use_audio_in_video": False},
        }
        if images is not None:
            inputs["multi_modal_data"]["image"] = images
        if videos is not None:
            inputs["multi_modal_data"]["video"] = videos
        if audios is not None:
            inputs["multi_modal_data"]["audio"] = audios

        outputs = model.vllm_engine.generate(
            [inputs],
            sampling_params=self._sampling_params(temperature=0.0, top_p=None, max_new_tokens=max_new_tokens),
        )
        if generation_timing is not None:
            generation_timing["streaming_first_token_enabled"] = False
            generation_timing["vllm_metrics_first_token_enabled"] = self._vllm_first_token_latency(outputs) is not None
            generation_timing["first_token_sec"] = self._vllm_first_token_latency(outputs)
            generation_timing["max_new_tokens"] = float(max_new_tokens)
        return self._clean_generated_text(outputs[0].outputs[0].text if outputs and outputs[0].outputs else "")

    def generate_answer(
        self,
        prompt: str,
        model: Any,
        tokenizer: Any,
        image_embeddings: Optional[torch.Tensor],
        temperature: float,
        top_p: Optional[float],
        num_beams: int,
        max_new_tokens: int,
        generation_timing: Optional[Dict[str, float]] = None,
    ) -> str:
        import time as _time

        prompt = self._strip_instruct_empty_think_prompt(prompt)
        if image_embeddings is not None:
            hf_model = getattr(model, "hf_model", model)
            thinker = self._thinker(hf_model)
            device = _generation_device(thinker)
            image_embeddings, memory_modalities = self._unwrap_memory_embeddings(image_embeddings)
            insert_text = os.environ.get(
                "STREAMCHAT_QWEN_OMNI_VLLM_MEMORY_INSERT_TEXT",
                "multimodal memory",
            )
            input_ids, text_prefix_len, insert_mode, insert_char_offset = self._memory_insert_token_offset(
                prompt,
                tokenizer,
                insert_text,
                device,
            )
            with torch.inference_mode():
                text_embeddings = thinker.get_input_embeddings()(input_ids)
            memory_embeddings = image_embeddings.to(device=device, dtype=text_embeddings.dtype)
            if memory_embeddings.ndim == 2:
                memory_embeddings = memory_embeddings.unsqueeze(0)
            raw_memory_len = int(memory_embeddings.shape[1])
            memory_modalities = self._compress_memory_modalities(memory_modalities, raw_memory_len)
            memory_embeddings = self._compress_memory_prompt_embeddings(memory_embeddings)
            memory_len = int(memory_embeddings.shape[1])
            text_token_ids = input_ids.squeeze(0).detach().cpu().tolist()
            if text_prefix_len > 0:
                prompt_embeds = torch.cat(
                    [
                        text_embeddings[:, :text_prefix_len, :],
                        memory_embeddings,
                        text_embeddings[:, text_prefix_len:, :],
                    ],
                    dim=1,
                )
            else:
                prompt_embeds = torch.cat([memory_embeddings, text_embeddings], dim=1)
            prompt_embeds = prompt_embeds.squeeze(0).detach().cpu()
            memory_token_ids, memory_hf_placeholder_summary, memory_bookkeeping_summary = (
                self._build_memory_bookkeeping_token_ids(
                tokenizer,
                hf_model,
                memory_len,
                memory_modalities,
                )
            )
            prompt_token_ids = (
                [int(token_id) for token_id in text_token_ids[:text_prefix_len]]
                + memory_token_ids
                + [int(token_id) for token_id in text_token_ids[text_prefix_len:]]
            )
            prompt_mrope_positions, prompt_mrope_position_delta = self._build_soft_memory_mrope_positions(
                memory_len=memory_len,
                text_len=len(text_token_ids),
                text_prefix_len=text_prefix_len,
                modalities=memory_modalities,
            )
            if memory_len > 0:
                mrope_grid_h, mrope_grid_w = self._soft_memory_mrope_grid_shape(memory_len)
                mrope_grid_t = int(math.ceil(memory_len / max(1, mrope_grid_h * mrope_grid_w)))
                mrope_time_stride = int(
                    os.environ.get("STREAMCHAT_QWEN_OMNI_VLLM_MEMORY_MROPE_TIME_STRIDE", "1") or "1"
                )
            else:
                mrope_grid_t, mrope_grid_h, mrope_grid_w, mrope_time_stride = 0, 0, 0, 1
            self._validate_prompt_embedding_payload(
                prompt_embeds,
                prompt_token_ids,
                prompt_mrope_positions,
            )
            print(
                f"[vLLM][prompt_embeds] shape={tuple(prompt_embeds.shape)} "
                f"prompt_token_ids_len={len(prompt_token_ids)} "
                f"memory_hf_placeholders={memory_hf_placeholder_summary!r} "
                f"memory_bookkeeping_token={memory_bookkeeping_summary!r} "
                f"memory_modalities={self._summarize_memory_modalities(memory_len, memory_modalities)!r} "
                f"raw_memory_len={raw_memory_len} compressed_memory_len={memory_len} "
                f"memory_insert_mode={insert_mode!r} memory_insert_text={insert_text!r} "
                f"memory_insert_char_offset={insert_char_offset} "
                f"memory_insert_token_offset={text_prefix_len} "
                f"mrope_grid=({mrope_grid_t},{mrope_grid_h},{mrope_grid_w}) "
                f"mrope_time_stride={max(1, mrope_time_stride)} "
                f"mrope_mode={os.environ.get('STREAMCHAT_QWEN_OMNI_VLLM_MEMORY_MROPE_MODE', 'linear')!r} "
                f"mrope_shape={tuple(prompt_mrope_positions.shape)} "
                f"mrope_max={int(prompt_mrope_positions.max().item()) if prompt_mrope_positions.numel() else 0} "
                f"mrope_delta={prompt_mrope_position_delta}"
            )
            generate_started_at = _time.time()
            outputs = model.vllm_engine.generate(
                [
                    {
                        "prompt_embeds": prompt_embeds,
                        "prompt_token_ids": prompt_token_ids,
                        "prompt_mrope_positions": prompt_mrope_positions,
                        "prompt_mrope_position_delta": prompt_mrope_position_delta,
                        "prompt": prompt,
                    }
                ],
                sampling_params=self._sampling_params(
                    temperature=temperature,
                    top_p=top_p,
                    max_new_tokens=max_new_tokens,
                ),
            )
            first_token_sec = self._vllm_first_token_latency(outputs)
            full_generate_sec = _time.time() - generate_started_at
            self._set_vllm_generation_timing(
                generation_timing,
                max_new_tokens=max_new_tokens,
                used_inputs_embeds=True,
                first_token_sec=first_token_sec,
                full_generate_sec=full_generate_sec,
                memory_token_count=memory_len,
                text_token_count=len(text_token_ids),
            )
            completion = outputs[0].outputs[0] if outputs and outputs[0].outputs else None
            raw_text = completion.text if completion is not None else ""
            cleaned = self._clean_generated_text(raw_text)
            if os.environ.get("STREAMCHAT_QWEN_OMNI_DEBUG_OUTPUTS", "0") == "1" or not cleaned:
                token_ids = getattr(completion, "token_ids", None) if completion is not None else None
                print(
                    "[vLLM][output] "
                    f"finish_reason={getattr(completion, 'finish_reason', None)!r} "
                    f"stop_reason={getattr(completion, 'stop_reason', None)!r} "
                    f"token_ids_len={len(token_ids) if token_ids is not None else None} "
                    f"raw_text={raw_text!r} cleaned_text={cleaned!r}"
                )
            if (
                os.environ.get("STREAMCHAT_QWEN_OMNI_DEGENERATE_RETRY", "1").strip() != "0"
                and self._is_degenerate_generation(cleaned)
            ):
                retry_tokens = int(os.environ.get("STREAMCHAT_QWEN_OMNI_RETRY_MAX_NEW_TOKENS", "384") or "384")
                print(
                    "[qwen3_omni][degenerate_retry] detected empty/repetitive output; "
                    f"retrying with temperature=0.0 max_tokens={retry_tokens}"
                )
                retry_started_at = _time.time()
                outputs = model.vllm_engine.generate(
                    [
                        {
                            "prompt_embeds": prompt_embeds,
                            "prompt_token_ids": prompt_token_ids,
                            "prompt_mrope_positions": prompt_mrope_positions,
                            "prompt_mrope_position_delta": prompt_mrope_position_delta,
                            "prompt": prompt,
                        }
                    ],
                    sampling_params=self._sampling_params(
                        temperature=0.0,
                        top_p=1.0,
                        max_new_tokens=min(max_new_tokens, retry_tokens),
                    ),
                )
                retry_first_token_sec = self._vllm_first_token_latency(outputs)
                retry_full_generate_sec = _time.time() - retry_started_at
                if generation_timing is not None:
                    generation_timing["retry_used"] = True
                    generation_timing["initial_first_token_sec"] = first_token_sec
                    generation_timing["initial_full_generate_sec"] = float(full_generate_sec)
                    generation_timing["retry_first_token_sec"] = retry_first_token_sec
                    generation_timing["retry_full_generate_sec"] = float(retry_full_generate_sec)
                    generation_timing["first_token_sec"] = (
                        float(full_generate_sec) + float(retry_first_token_sec)
                        if retry_first_token_sec is not None
                        else None
                    )
                    generation_timing["full_generate_sec"] = float(full_generate_sec + retry_full_generate_sec)
                    generation_timing["vllm_metrics_first_token_enabled"] = retry_first_token_sec is not None
                completion = outputs[0].outputs[0] if outputs and outputs[0].outputs else None
                raw_text = completion.text if completion is not None else ""
                cleaned = self._clean_generated_text(raw_text)
            return cleaned

        generate_started_at = _time.time()
        outputs = model.vllm_engine.generate(
            [{"prompt": prompt}],
            sampling_params=self._sampling_params(
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
            ),
        )
        self._set_vllm_generation_timing(
            generation_timing,
            max_new_tokens=max_new_tokens,
            used_inputs_embeds=False,
            first_token_sec=self._vllm_first_token_latency(outputs),
            full_generate_sec=_time.time() - generate_started_at,
        )
        return self._clean_generated_text(outputs[0].outputs[0].text if outputs and outputs[0].outputs else "")



class Gemma4OmniTFAdapter(ModelBackendAdapter):
    backend_name = "gemma4_omni_tf"

    def get_model_family(self) -> str:
        return "gemma4_omni"

    def get_prompt_image_token(self) -> str:
        return "multimodal input"

    def supports_audio_memory(self) -> bool:
        return os.environ.get("STREAMCHAT_GEMMA4_AUDIO_MEMORY", "0").strip() == "1"

    def use_text_memory_retrieval(self) -> bool:
        return True

    def prefer_native_memory_descriptions(self) -> bool:
        return os.environ.get("STREAMCHAT_GEMMA4_NATIVE_MEMORY_TEXT", "1").strip() != "0"

    def _require_gemma4_runtime(self) -> None:
        import transformers

        if not hasattr(transformers, "AutoModelForMultimodalLM"):
            raise RuntimeError(
                "Gemma4 Omni backend requires a recent Transformers runtime with "
                "`AutoModelForMultimodalLM`."
            )

    def _require_native_processor(self, processor: Any, model_path: str) -> None:
        processor_name = type(processor).__name__
        if not hasattr(processor, "apply_chat_template") or not getattr(processor, "chat_template", None):
            raise RuntimeError(
                "Gemma4 Omni backend requires Gemma4UnifiedProcessor with a chat template. "
                f"AutoProcessor for {model_path!r} returned {processor_name} without a usable chat_template. "
                "Use the instruction-tuned checkpoint, e.g. google/gemma-4-12B-it, and a Transformers "
                "runtime that includes gemma4_unified processor support."
            )
        if "Processor" not in processor_name:
            raise RuntimeError(
                "Gemma4 Omni backend expected a native multimodal processor, got "
                f"{processor_name}. This would drop image/audio/video inputs before generation."
            )

    def _load_max_memory(self, env_name: str) -> Optional[Dict[Any, Any]]:
        raw = os.environ.get(env_name, "").strip()
        if not raw:
            return None
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise RuntimeError(f"{env_name} must be a JSON object, got: {raw}")
        normalized: Dict[Any, Any] = {}
        for key, value in payload.items():
            normalized_key: Any = key
            if isinstance(key, str) and key.isdigit():
                normalized_key = int(key)
            normalized[normalized_key] = value
        return normalized

    def _clean_generated_text(self, text: str) -> str:
        text = (text or "").strip()
        final_markers = (
            "Final Answer Formulation:",
            "**Final Answer Formulation:**",
            "Final Answer:",
            "**Final Answer:**",
            "Answer:",
            "**Answer:**",
        )
        for marker in final_markers:
            if marker in text:
                text = text.split(marker, 1)[1]
                break
        text = re.sub(r"```\s*(?:thought|analysis).*?(?:```|$)", "", text, flags=re.IGNORECASE | re.DOTALL)
        text = re.sub(r"<\|channel>_?(?:thought|analysis)\s*<channel\|>", "", text, flags=re.IGNORECASE)
        text = re.sub(r"<\|channel>_?(?:thought|analysis).*?<channel\|>", "", text, flags=re.IGNORECASE | re.DOTALL)
        if re.search(r"<\|channel>_?(?:thought|analysis)", text, flags=re.IGNORECASE):
            text = re.sub(r"<\|channel>_?(?:thought|analysis).*", "", text, flags=re.IGNORECASE | re.DOTALL)
        text = re.sub(r"^\s*[._`-]*\s*(?:thought|analysis)\b[:_\s-]*", "", text, flags=re.IGNORECASE)
        for marker in (
            "<|turn>model",
            "<turn|>",
            "<channel|>",
            "<|end|>",
            "<|im_end|>",
            "<eos>",
        ):
            text = text.replace(marker, "")
        text = re.sub(r"^\s*[._`-]*\s*(?:thought|analysis)\b[:_\s-]*", "", text, flags=re.IGNORECASE)
        return text.strip()

    def _normalize_prompt_text(self, prompt: str) -> str:
        prompt = str(prompt or "")
        user_blocks = re.findall(r"<\|im_start\|>user\n(.*?)(?:<\|im_end\|>|$)", prompt, flags=re.DOTALL)
        if user_blocks:
            prompt = user_blocks[-1]
        else:
            prompt = re.sub(r"<\|im_start\|>system\n.*?<\|im_end\|>", "", prompt, flags=re.DOTALL)
            prompt = re.sub(r"<\|im_start\|>assistant\n.*$", "", prompt, flags=re.DOTALL)
            prompt = prompt.replace("<|im_start|>user", "").replace("<|im_end|>", "")
        prompt = re.sub(r"<think>\s*</think>", "", prompt, flags=re.DOTALL)
        prompt = re.sub(r"<\|channel>_?thought\s*<channel\|>", "", prompt)
        prompt = prompt.replace("<image>", "").replace("<|image|>", "")
        return prompt.strip()

    def _parse_response(self, processor: Any, response: str) -> str:
        if hasattr(processor, "parse_response"):
            parsed = processor.parse_response(response)
            if isinstance(parsed, str):
                return self._clean_generated_text(parsed)
            if isinstance(parsed, dict):
                for key in ("final_answer", "answer", "text", "content"):
                    value = parsed.get(key)
                    if isinstance(value, str) and value.strip():
                        return self._clean_generated_text(value)
                return self._clean_generated_text(json.dumps(parsed, ensure_ascii=False))
        return self._clean_generated_text(response)

    def _native_token_id(self, processor: Any, model: Any, modality: str) -> Optional[int]:
        base_tokenizer = getattr(processor, "tokenizer", processor)
        modality = str(modality or "image").strip().lower()
        if modality in {"video", "visual"}:
            modality = "image"
        attr_names = {
            "image": ("image_token_id", "image_token", "<image>"),
            "audio": ("audio_token_id", "audio_token", "<audio>"),
        }.get(modality, ("image_token_id", "image_token", "<image>"))
        id_attr, token_attr, fallback_token = attr_names
        token_id = getattr(getattr(model, "config", None), id_attr, None)
        if token_id is None:
            token_id = getattr(base_tokenizer, id_attr, None)
        if token_id is None and hasattr(base_tokenizer, "convert_tokens_to_ids"):
            token_text = getattr(processor, token_attr, None) or getattr(base_tokenizer, token_attr, None)
            candidates = [token_text, fallback_token]
            if modality == "image":
                candidates.extend(["<|image|>", "<image_soft_token>"])
            elif modality == "audio":
                candidates.extend(["<|audio|>", "<audio_soft_token>"])
            for candidate in candidates:
                if not candidate:
                    continue
                candidate_id = base_tokenizer.convert_tokens_to_ids(candidate)
                if candidate_id is not None and candidate_id != getattr(base_tokenizer, "unk_token_id", None):
                    token_id = candidate_id
                    break
        return int(token_id) if token_id is not None else None

    def _build_memory_input_ids(
        self,
        processor: Any,
        model: Any,
        memory_len: int,
        modalities: Optional[Any],
        dtype: torch.dtype,
        device: torch.device,
        batch_size: int,
    ) -> torch.Tensor:
        image_token_id = self._native_token_id(processor, model, "image")
        if image_token_id is None:
            raise RuntimeError("Gemma4 memory injection requires a native image_token_id.")
        audio_token_id = self._native_token_id(processor, model, "audio")

        token_ids: List[int] = []
        if isinstance(modalities, str):
            token_id = audio_token_id if modalities.strip().lower() == "audio" and audio_token_id is not None else image_token_id
            token_ids = [int(token_id)] * memory_len
        elif isinstance(modalities, (list, tuple)) and modalities and isinstance(modalities[0], dict):
            for span in modalities:
                modality = str(span.get("modality", "video") or "video").strip().lower()
                length = int(span.get("length", span.get("tokens", 0)) or 0)
                if length <= 0:
                    start = int(span.get("start", 0) or 0)
                    end = int(span.get("end", start) or start)
                    length = max(0, end - start)
                if length <= 0:
                    continue
                token_id = image_token_id
                if modality == "audio" and audio_token_id is not None:
                    token_id = audio_token_id
                token_ids.extend([int(token_id)] * length)
        elif modalities is not None:
            for modality in modalities:
                modality = str(modality or "video").strip().lower()
                token_id = audio_token_id if modality == "audio" and audio_token_id is not None else image_token_id
                token_ids.append(int(token_id))

        if len(token_ids) < memory_len:
            token_ids.extend([int(image_token_id)] * (memory_len - len(token_ids)))
        token_ids = token_ids[:memory_len]
        return torch.tensor(token_ids, dtype=dtype, device=device).unsqueeze(0).expand(batch_size, -1)

    def _special_token_id(self, processor: Any, token_attr: str, fallback_token: str) -> Optional[int]:
        base_tokenizer = getattr(processor, "tokenizer", processor)
        token_text = getattr(processor, token_attr, None) or getattr(base_tokenizer, token_attr, None) or fallback_token
        if token_text is None or not hasattr(base_tokenizer, "convert_tokens_to_ids"):
            return None
        token_id = base_tokenizer.convert_tokens_to_ids(token_text)
        if token_id is None or token_id == getattr(base_tokenizer, "unk_token_id", None):
            return None
        return int(token_id)

    def _build_memory_prefix_inputs(
        self,
        processor: Any,
        model: Any,
        memory_len: int,
        modalities: Optional[Any],
        dtype: torch.dtype,
        device: torch.device,
        batch_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        image_token_id = self._native_token_id(processor, model, "image")
        if image_token_id is None:
            raise RuntimeError("Gemma4 memory injection requires a native image_token_id.")
        audio_token_id = self._native_token_id(processor, model, "audio")
        boi_id = self._special_token_id(processor, "boi_token", "<|image>")
        eoi_id = self._special_token_id(processor, "eoi_token", "<image|>")
        boa_id = self._special_token_id(processor, "boa_token", "<|audio>")
        eoa_id = self._special_token_id(processor, "eoa_token", "<audio|>")

        def normalize_modality(value: Any) -> str:
            modality = str(value or "image").strip().lower()
            if modality in {"audio", "speech"} and audio_token_id is not None:
                return "audio"
            return "image"

        spans: List[Tuple[str, int]] = []
        consumed = 0
        if isinstance(modalities, str):
            spans.append((normalize_modality(modalities), memory_len))
            consumed = memory_len
        elif isinstance(modalities, (list, tuple)) and modalities and isinstance(modalities[0], dict):
            for span in modalities:
                length = int(span.get("length", span.get("tokens", 0)) or 0)
                if length <= 0:
                    start = int(span.get("start", 0) or 0)
                    end = int(span.get("end", start) or start)
                    length = max(0, end - start)
                if length <= 0:
                    continue
                length = min(length, memory_len - consumed)
                if length <= 0:
                    break
                spans.append((normalize_modality(span.get("modality", "image")), length))
                consumed += length
        elif modalities is not None:
            current_modality = None
            current_len = 0
            for modality_raw in list(modalities)[:memory_len]:
                modality = normalize_modality(modality_raw)
                if current_modality is None:
                    current_modality = modality
                    current_len = 1
                elif modality == current_modality:
                    current_len += 1
                else:
                    spans.append((current_modality, current_len))
                    current_modality = modality
                    current_len = 1
                consumed += 1
            if current_modality is not None and current_len > 0:
                spans.append((current_modality, current_len))
        if consumed < memory_len:
            spans.append(("image", memory_len - consumed))
        if not spans:
            spans = [("image", memory_len)]

        prefix_ids: List[int] = []
        soft_mask: List[bool] = []
        for modality, length in spans:
            if length <= 0:
                continue
            if modality == "audio" and audio_token_id is not None:
                if boa_id is not None:
                    prefix_ids.append(boa_id)
                    soft_mask.append(False)
                prefix_ids.extend([int(audio_token_id)] * length)
                soft_mask.extend([True] * length)
                if eoa_id is not None:
                    prefix_ids.append(eoa_id)
                    soft_mask.append(False)
            else:
                if boi_id is not None:
                    prefix_ids.append(boi_id)
                    soft_mask.append(False)
                prefix_ids.extend([int(image_token_id)] * length)
                soft_mask.extend([True] * length)
                if eoi_id is not None:
                    prefix_ids.append(eoi_id)
                    soft_mask.append(False)

        if sum(soft_mask) != memory_len:
            raise RuntimeError(
                "Gemma4 native memory prefix/token count mismatch: "
                f"soft_slots={sum(soft_mask)} memory_len={memory_len} spans={spans}"
            )
        ids = torch.tensor(prefix_ids, dtype=dtype, device=device).unsqueeze(0).expand(batch_size, -1)
        mask = torch.tensor(soft_mask, dtype=torch.bool, device=device).unsqueeze(0).expand(batch_size, -1)
        return ids, mask

    def _inputs_to_device(self, inputs: Any, model: Any) -> Any:
        device = getattr(model, "device", None) or _generation_device(model)
        try:
            return inputs.to(device)
        except Exception:
            return {
                key: value.to(device) if hasattr(value, "to") else value
                for key, value in dict(inputs).items()
            }

    def load_generation_model(
        self,
        model_path: str,
        device_map: str,
        local_files_only: bool,
        loader_model_name: Optional[str] = None,
    ) -> Tuple[Any, Any, Any]:
        self._require_gemma4_runtime()
        from transformers import AutoModelForMultimodalLM

        processor = AutoProcessor.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
        self._require_native_processor(processor, model_path)
        self._processor = processor
        tokenizer = getattr(processor, "tokenizer", None) or AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            use_fast=False,
            local_files_only=local_files_only,
        )
        model = AutoModelForMultimodalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=local_files_only,
            dtype=os.environ.get("STREAMCHAT_GEMMA4_DTYPE", "auto"),
            device_map=device_map,
            attn_implementation=os.environ.get("STREAMCHAT_GEMMA4_ATTN", "sdpa"),
            max_memory=self._load_max_memory("STREAMCHAT_GEMMA4_MAX_MEMORY"),
        )
        model.eval()
        return tokenizer, model, processor

    def load_memory_model(
        self,
        model_path: str,
        device_map: str,
        local_files_only: bool,
        loader_model_name: Optional[str] = None,
    ) -> Any:
        _, model, _ = self.load_generation_model(
            model_path,
            device_map,
            local_files_only,
            loader_model_name=loader_model_name,
        )
        return model

    def build_image_processor(self, model: Any, image_processor: Any) -> Any:
        return image_processor

    def encode_frames(
        self,
        frame_images: Iterable[Image.Image],
        image_processor: Any,
        model: Any,
        device: str,
    ) -> List[torch.Tensor]:
        self._require_gemma4_runtime()
        frame_images = list(frame_images)
        if not frame_images:
            return []

        processor = getattr(self, "_processor", None) or image_processor
        base_image_processor = getattr(processor, "image_processor", processor)
        if base_image_processor is None or not callable(base_image_processor):
            raise RuntimeError("Gemma4 frame encoding requires Gemma4UnifiedImageProcessor.")
        if not hasattr(model, "get_image_features"):
            raise RuntimeError("Gemma4 model does not expose get_image_features() for memory encoding.")

        target_device = _generation_device(model)
        batch_size = int(os.environ.get("STREAMCHAT_GEMMA4_FRAME_BATCH", "4") or "4")
        if batch_size <= 0:
            batch_size = len(frame_images)
        features: List[torch.Tensor] = []

        for batch_start in range(0, len(frame_images), batch_size):
            batch_images = frame_images[batch_start : batch_start + batch_size]
            processed = base_image_processor(images=batch_images, return_tensors="pt")
            pixel_values = processed.get("pixel_values")
            image_position_ids = processed.get("image_position_ids")
            if pixel_values is None or image_position_ids is None:
                raise RuntimeError(
                    "Gemma4 image processor did not return pixel_values and image_position_ids "
                    "for frame encoding."
                )
            pixel_values = pixel_values.to(target_device)
            image_position_ids = image_position_ids.to(target_device)

            with torch.inference_mode():
                image_outputs = model.get_image_features(
                    pixel_values=pixel_values,
                    image_position_ids=image_position_ids,
                    return_dict=True,
                )
                visual_embeddings = getattr(image_outputs, "pooler_output", None)
                if visual_embeddings is None:
                    raise RuntimeError("Gemma4 get_image_features() returned no pooler_output.")

            counts_raw = processed.get("num_soft_tokens_per_image")
            if counts_raw is None:
                valid_mask = ~((image_position_ids == -1).all(dim=-1))
                counts = [int(item) for item in valid_mask.sum(dim=1).detach().cpu().tolist()]
            else:
                counts = [int(item) for item in counts_raw]
            if len(counts) != len(batch_images):
                raise RuntimeError(
                    f"Gemma4 processor returned {len(counts)} image token counts for "
                    f"{len(batch_images)} frames."
                )
            if sum(counts) != int(visual_embeddings.shape[0]):
                valid_mask = ~((image_position_ids == -1).all(dim=-1))
                counts = [int(item) for item in valid_mask.sum(dim=1).detach().cpu().tolist()]
            if sum(counts) != int(visual_embeddings.shape[0]):
                raise RuntimeError(
                    "Gemma4 visual token split failed: "
                    f"counts={counts}, total_tokens={int(visual_embeddings.shape[0])}"
                )

            offset = 0
            for count in counts:
                if count <= 0:
                    raise RuntimeError(f"Invalid Gemma4 visual token count per frame: {counts}")
                frame_tokens = visual_embeddings[offset : offset + count]
                features.append(frame_tokens.unsqueeze(0).detach().cpu())
                offset += count

            del processed, pixel_values, image_position_ids, image_outputs, visual_embeddings
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return features

    def generate_answer(
        self,
        prompt: str,
        model: Any,
        tokenizer: Any,
        image_embeddings: Optional[torch.Tensor],
        temperature: float,
        top_p: Optional[float],
        num_beams: int,
        max_new_tokens: int,
        generation_timing: Optional[Dict[str, float]] = None,
    ) -> str:
        processor = getattr(self, "_processor", None) or tokenizer
        if processor is None or not hasattr(processor, "apply_chat_template"):
            raise RuntimeError("Gemma4 text generation requires a native Gemma processor.")
        prompt = self._normalize_prompt_text(prompt)
        if image_embeddings is not None:
            memory_prefix = os.environ.get(
                "STREAMCHAT_GEMMA4_MEMORY_PROMPT_PREFIX",
                "You are given multimodal memory embeddings immediately before this text. Treat those embeddings as direct visual and audio evidence from the video stream, not as optional background. The question may ask for visual-only details that are missing from the transcript. Answer directly from the visual/audio memory when needed. Do not say the context does not mention it. Do not output reasoning, analysis, self-checks, or thinking; output only the final answer."
            ).strip()
            if memory_prefix:
                prompt = memory_prefix + "\n\n" + prompt
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self._inputs_to_device(inputs, model)
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, device=input_ids.device)
        input_len = input_ids.shape[-1]
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0,
            "num_beams": num_beams,
        }
        if temperature > 0:
            generation_kwargs["temperature"] = temperature
        if top_p is not None:
            generation_kwargs["top_p"] = top_p
        repetition_penalty = os.environ.get("STREAMCHAT_GEMMA4_REPETITION_PENALTY", "").strip()
        if repetition_penalty:
            generation_kwargs["repetition_penalty"] = float(repetition_penalty)
        no_repeat_ngram_size = os.environ.get("STREAMCHAT_GEMMA4_NO_REPEAT_NGRAM_SIZE", "").strip()
        if no_repeat_ngram_size:
            generation_kwargs["no_repeat_ngram_size"] = int(no_repeat_ngram_size)
        min_new_tokens = os.environ.get("STREAMCHAT_GEMMA4_MIN_NEW_TOKENS", "").strip()
        if min_new_tokens:
            generation_kwargs["min_new_tokens"] = int(min_new_tokens)

        memory_modalities = None
        if isinstance(image_embeddings, Mapping):
            memory_modalities = image_embeddings.get("modalities")
            if memory_modalities is None:
                memory_modalities = image_embeddings.get("modality_spans")
            image_embeddings = image_embeddings.get("embeddings")

        def stream_generate(generate_call_kwargs: Dict[str, Any], skip_prompt: bool) -> Any:
            import threading
            import time as _time

            from transformers import TextIteratorStreamer

            assert generation_timing is not None
            streamer_tokenizer = getattr(processor, "tokenizer", processor)
            streamer = TextIteratorStreamer(
                streamer_tokenizer,
                skip_prompt=skip_prompt,
                skip_special_tokens=False,
                timeout=600,
            )
            errors: List[BaseException] = []
            started_at = _time.time()
            generation_timing["streaming_first_token_enabled"] = True
            generation_timing["max_new_tokens"] = float(max_new_tokens)

            def worker() -> None:
                try:
                    with torch.inference_mode():
                        model.generate(**generate_call_kwargs, streamer=streamer)
                except BaseException as exc:
                    errors.append(exc)
                    try:
                        streamer.on_finalized_text("", stream_end=True)
                    except Exception:
                        pass

            thread = threading.Thread(target=worker, daemon=True)
            thread.start()
            chunks: List[str] = []
            saw_first = False
            for text in streamer:
                if text and not saw_first:
                    generation_timing["first_token_sec"] = _time.time() - started_at
                    saw_first = True
                chunks.append(text)
            thread.join()
            generation_timing["full_generate_sec"] = _time.time() - started_at
            if not saw_first:
                generation_timing["first_token_sec"] = None
            if errors:
                raise errors[0]
            return "".join(chunks)

        def parse_or_retry_empty(
            response: str,
            generate_call_kwargs: Dict[str, Any],
            skip_prompt: bool,
            retry_input_len: int,
        ) -> str:
            parsed = self._parse_response(processor, response)
            if parsed or generation_timing is None:
                return parsed
            if os.environ.get("STREAMCHAT_GEMMA4_EMPTY_RETRY", "1").strip() == "0":
                return parsed

            initial_first_token_sec = generation_timing.get("first_token_sec")
            initial_full_generate_sec = generation_timing.get("full_generate_sec")
            retry_max_new_tokens = int(os.environ.get("STREAMCHAT_GEMMA4_EMPTY_RETRY_MAX_NEW_TOKENS", "384") or "384")
            retry_min_new_tokens = int(os.environ.get("STREAMCHAT_GEMMA4_EMPTY_RETRY_MIN_NEW_TOKENS", "8") or "8")
            retry_kwargs = dict(generate_call_kwargs)
            retry_kwargs["do_sample"] = False
            retry_kwargs.pop("temperature", None)
            retry_kwargs.pop("top_p", None)
            retry_kwargs["max_new_tokens"] = min(max_new_tokens, max(1, retry_max_new_tokens))
            if retry_min_new_tokens > 0:
                retry_kwargs["min_new_tokens"] = min(retry_min_new_tokens, int(retry_kwargs["max_new_tokens"]))

            print(
                "[gemma4][empty_retry] cleaned output was empty; "
                f"retrying with do_sample=False max_new_tokens={retry_kwargs['max_new_tokens']} "
                f"min_new_tokens={retry_kwargs.get('min_new_tokens')} stream=True"
            )
            retry_response = stream_generate(retry_kwargs, skip_prompt=skip_prompt)
            retry_first_token_sec = generation_timing.get("first_token_sec")
            retry_full_generate_sec = generation_timing.get("full_generate_sec")
            generation_timing["retry_used"] = True
            generation_timing["empty_retry_used"] = True
            generation_timing["retry_streaming"] = True
            generation_timing["initial_first_token_sec"] = initial_first_token_sec
            generation_timing["initial_full_generate_sec"] = initial_full_generate_sec
            generation_timing["retry_first_token_sec"] = retry_first_token_sec
            generation_timing["retry_full_generate_sec"] = retry_full_generate_sec
            if isinstance(initial_full_generate_sec, (int, float)) and isinstance(retry_full_generate_sec, (int, float)):
                generation_timing["full_generate_sec"] = float(initial_full_generate_sec) + float(retry_full_generate_sec)
            if isinstance(initial_full_generate_sec, (int, float)) and isinstance(retry_first_token_sec, (int, float)):
                generation_timing["first_token_sec"] = float(initial_full_generate_sec) + float(retry_first_token_sec)
            else:
                generation_timing["first_token_sec"] = None
            return self._parse_response(processor, retry_response)

        with torch.inference_mode():
            if image_embeddings is None:
                if generation_timing is not None:
                    generation_timing["used_inputs_embeds"] = False
                    generation_timing["text_token_count"] = float(input_ids.shape[-1])
                    response = stream_generate(
                        {
                            **inputs,
                            **generation_kwargs,
                        },
                        skip_prompt=True,
                    )
                    if os.environ.get("STREAMCHAT_GEMMA4_DEBUG_OUTPUTS", "0").strip() == "1":
                        print(f"[gemma4][raw_response] {response!r}")
                    return parse_or_retry_empty(
                        response,
                        {
                            **inputs,
                            **generation_kwargs,
                        },
                        skip_prompt=True,
                        retry_input_len=input_len,
                    )
                outputs = model.generate(**inputs, **generation_kwargs)
            else:
                text_embeddings = model.get_input_embeddings()(input_ids)
                image_embeddings = image_embeddings.to(
                    device=text_embeddings.device,
                    dtype=text_embeddings.dtype,
                )
                if image_embeddings.ndim == 2:
                    image_embeddings = image_embeddings.unsqueeze(0)
                elif image_embeddings.ndim != 3:
                    raise RuntimeError(
                        f"Gemma4 memory embeddings must be 2D or 3D, got {tuple(image_embeddings.shape)}"
                    )
                if image_embeddings.shape[0] != text_embeddings.shape[0]:
                    if image_embeddings.shape[0] == 1:
                        image_embeddings = image_embeddings.expand(text_embeddings.shape[0], -1, -1)
                    else:
                        raise RuntimeError(
                            "Gemma4 memory embedding batch does not match text batch: "
                            f"{tuple(image_embeddings.shape)} vs {tuple(text_embeddings.shape)}"
                        )
                memory_prefix_ids, memory_soft_mask = self._build_memory_prefix_inputs(
                    processor,
                    model,
                    image_embeddings.shape[1],
                    memory_modalities,
                    input_ids.dtype,
                    input_ids.device,
                    input_ids.shape[0],
                )
                base_tokenizer = getattr(processor, "tokenizer", processor)
                newline_ids = base_tokenizer.encode("\n", add_special_tokens=False) if hasattr(base_tokenizer, "encode") else []
                newline_id = newline_ids[0] if newline_ids else None
                insert_pos = 1
                if newline_id is not None:
                    row_ids = input_ids[0].detach().cpu().tolist()
                    for idx, token_id in enumerate(row_ids[:16]):
                        if int(token_id) == int(newline_id):
                            insert_pos = idx + 1
                            break
                input_prefix = input_ids[:, :insert_pos]
                input_suffix = input_ids[:, insert_pos:]
                merged_input_ids = torch.cat([input_prefix, memory_prefix_ids, input_suffix], dim=1)
                prefix_soft_mask = torch.zeros_like(input_prefix, dtype=torch.bool, device=input_ids.device)
                suffix_soft_mask = torch.zeros_like(input_suffix, dtype=torch.bool, device=input_ids.device)
                merged_soft_mask = torch.cat([prefix_soft_mask, memory_soft_mask, suffix_soft_mask], dim=1)

                pad_token_id = getattr(getattr(model, "config", None), "pad_token_id", None)
                text_config = getattr(getattr(model, "config", None), "text_config", None)
                if pad_token_id is None and text_config is not None:
                    pad_token_id = getattr(text_config, "pad_token_id", None)
                if pad_token_id is None:
                    pad_token_id = getattr(getattr(processor, "tokenizer", processor), "pad_token_id", 0) or 0
                llm_input_ids = merged_input_ids.clone()
                llm_input_ids = torch.where(merged_soft_mask, torch.full_like(llm_input_ids, int(pad_token_id)), llm_input_ids)
                inputs_embeds = model.get_input_embeddings()(llm_input_ids)
                for batch_idx in range(inputs_embeds.shape[0]):
                    if int(merged_soft_mask[batch_idx].sum().item()) != int(image_embeddings.shape[1]):
                        raise RuntimeError("Gemma4 memory soft mask does not match memory embedding length.")
                    inputs_embeds[batch_idx, merged_soft_mask[batch_idx]] = image_embeddings[batch_idx].to(
                        dtype=inputs_embeds.dtype
                    )

                memory_attention = torch.ones(
                    (attention_mask.shape[0], memory_prefix_ids.shape[1]),
                    dtype=attention_mask.dtype,
                    device=attention_mask.device,
                )
                merged_attention = torch.cat([memory_attention, attention_mask], dim=1)
                merged_mm_token_type_ids = None
                if hasattr(processor, "create_mm_token_type_ids"):
                    mm_rows = processor.create_mm_token_type_ids(merged_input_ids.detach().cpu().tolist())
                    merged_mm_token_type_ids = torch.tensor(mm_rows, dtype=torch.long, device=merged_input_ids.device)
                input_len = merged_input_ids.shape[-1]
                generate_inputs = {
                    "input_ids": merged_input_ids,
                    "inputs_embeds": inputs_embeds,
                    "attention_mask": merged_attention,
                }
                if merged_mm_token_type_ids is not None:
                    generate_inputs["mm_token_type_ids"] = merged_mm_token_type_ids
                if generation_timing is not None:
                    generation_timing["used_inputs_embeds"] = True
                    generation_timing["memory_token_count"] = float(image_embeddings.shape[1])
                    generation_timing["text_token_count"] = float(input_ids.shape[-1])
                    response = stream_generate(
                        {
                            **generate_inputs,
                            **generation_kwargs,
                        },
                        skip_prompt=True,
                    )
                    if os.environ.get("STREAMCHAT_GEMMA4_DEBUG_OUTPUTS", "0").strip() == "1":
                        print(f"[gemma4][raw_response] {response!r}")
                    return parse_or_retry_empty(
                        response,
                        {
                            **generate_inputs,
                            **generation_kwargs,
                        },
                        skip_prompt=True,
                        retry_input_len=input_len,
                    )
                outputs = model.generate(
                    **generate_inputs,
                    **generation_kwargs,
                )
        output_ids = outputs[0]
        response_ids = output_ids[input_len:] if output_ids.shape[-1] > input_len else output_ids
        response = processor.decode(response_ids, skip_special_tokens=False)
        if os.environ.get("STREAMCHAT_GEMMA4_DEBUG_OUTPUTS", "0").strip() == "1":
            print(f"[gemma4][raw_response] {response!r}")
        return self._parse_response(processor, response)

    def supports_mm_start_end(self, model: Any) -> bool:
        return False

    def encode_audio_file(
        self,
        audio_path: Path,
        processor: Any,
        model: Any,
        device: str,
    ) -> Optional[torch.Tensor]:
        self._require_gemma4_runtime()
        feature_extractor = getattr(processor, "feature_extractor", None)
        if feature_extractor is None:
            raise RuntimeError("Gemma4 audio memory requires Gemma4UnifiedAudioFeatureExtractor.")
        audio_model = model if hasattr(model, "get_audio_features") else getattr(model, "model", None)
        if audio_model is None or not hasattr(audio_model, "get_audio_features"):
            raise RuntimeError("Gemma4 model does not expose get_audio_features() for audio memory.")

        import librosa

        sampling_rate = int(getattr(feature_extractor, "sampling_rate", 16000))
        audio, _ = librosa.load(str(audio_path), sr=sampling_rate, mono=True)
        if audio.size == 0:
            return None

        max_tokens = int(os.environ.get("STREAMCHAT_GEMMA4_AUDIO_MAX_TOKENS", "4096") or "4096")
        processed = feature_extractor(
            audio,
            sampling_rate=sampling_rate,
            max_length=max_tokens if max_tokens > 0 else None,
            truncation=max_tokens > 0,
            return_tensors="pt",
        )
        input_features = processed.get("input_features")
        input_features_mask = processed.get("input_features_mask")
        if input_features is None:
            raise RuntimeError("Gemma4 audio feature extractor did not return input_features.")

        target_device = _generation_device(audio_model)
        input_features = input_features.to(target_device)
        if input_features_mask is not None:
            input_features_mask = input_features_mask.to(target_device)

        with torch.inference_mode():
            outputs = audio_model.get_audio_features(
                input_features=input_features,
                input_features_mask=input_features_mask,
                return_dict=True,
            )
        audio_features = getattr(outputs, "pooler_output", None)
        attention_mask = getattr(outputs, "attention_mask", None)
        if audio_features is None or audio_features.numel() == 0:
            return None
        if attention_mask is not None:
            audio_features = audio_features[attention_mask.to(audio_features.device)]
        else:
            audio_features = audio_features.reshape(-1, audio_features.shape[-1])
        stride = max(1, int(os.environ.get("STREAMCHAT_GEMMA4_AUDIO_TOKEN_STRIDE", "1") or "1"))
        if stride > 1:
            audio_features = audio_features[::stride]
        return audio_features.detach().cpu()

    def describe_audio_visual_clip(
        self,
        image_paths: List[Path],
        audio_path: Optional[Any],
        processor: Any,
        model: Any,
        prompt: str,
        max_new_tokens: int = 96,
        generation_timing: Optional[Dict[str, Any]] = None,
    ) -> str:
        self._require_gemma4_runtime()
        content: List[Dict[str, str]] = []
        image_key = os.environ.get("STREAMCHAT_GEMMA4_IMAGE_FIELD", "url").strip() or "url"
        for image_path in image_paths:
            content.append({"type": "image", image_key: str(image_path)})

        # Gemma 4 recommends image/video before text and audio after text.
        content.append({"type": "text", "text": prompt})

        audio_paths: List[Path] = []
        if audio_path is not None:
            if isinstance(audio_path, (list, tuple)):
                audio_paths = [Path(item) for item in audio_path if item is not None]
            else:
                audio_paths = [Path(audio_path)]
        use_audio = os.environ.get("STREAMCHAT_GEMMA4_USE_AUDIO", "1").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        if use_audio:
            for one_audio_path in audio_paths:
                content.append({"type": "audio", "audio": str(one_audio_path)})
        messages = [{"role": "user", "content": content}]

        audio_load_patch = None
        audio_load_backend = os.environ.get("STREAMCHAT_GEMMA4_AUDIO_LOAD_BACKEND", "librosa").strip().lower()
        if use_audio and audio_paths and audio_load_backend in {"librosa", "torchcodec"}:
            try:
                import transformers.audio_utils as _gemma_audio_utils
                import transformers.processing_utils as _gemma_processing_utils

                original_load_audio = getattr(_gemma_processing_utils, "load_audio", None)

                def _load_audio_with_backend(audio, sampling_rate=16000, timeout=None):
                    return _gemma_audio_utils.load_audio(
                        audio,
                        sampling_rate=sampling_rate,
                        timeout=timeout,
                        backend=audio_load_backend,
                    )

                _gemma_processing_utils.load_audio = _load_audio_with_backend
                audio_load_patch = (_gemma_processing_utils, original_load_audio)
            except Exception as exc:
                print(f"[gemma4][audio_load_backend] failed to set {audio_load_backend}: {exc}")

        try:
            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                add_generation_prompt=True,
                enable_thinking=False,
            )
        finally:
            if audio_load_patch is not None:
                module, original = audio_load_patch
                if original is not None:
                    module.load_audio = original
        inputs = self._inputs_to_device(inputs, model)
        input_len = inputs["input_ids"].shape[-1]
        if generation_timing is not None:
            import threading
            import time as _time

            from transformers import TextIteratorStreamer

            def stream_once(generate_kwargs: Dict[str, Any]) -> Tuple[str, Optional[float], float]:
                streamer_tokenizer = getattr(processor, "tokenizer", processor)
                streamer = TextIteratorStreamer(
                    streamer_tokenizer,
                    skip_prompt=True,
                    skip_special_tokens=False,
                    timeout=600,
                )
                errors: List[BaseException] = []
                started_at = _time.time()

                def worker() -> None:
                    try:
                        with torch.inference_mode():
                            model.generate(**generate_kwargs, streamer=streamer)
                    except BaseException as exc:
                        errors.append(exc)
                        try:
                            streamer.on_finalized_text("", stream_end=True)
                        except Exception:
                            pass

                thread = threading.Thread(target=worker, daemon=True)
                thread.start()
                chunks: List[str] = []
                saw_first = False
                first_token_sec: Optional[float] = None
                for text in streamer:
                    if text and not saw_first:
                        first_token_sec = _time.time() - started_at
                        saw_first = True
                    chunks.append(text)
                thread.join()
                full_generate_sec = _time.time() - started_at
                if errors:
                    raise errors[0]
                return "".join(chunks), first_token_sec, full_generate_sec

            generation_timing["streaming_first_token_enabled"] = True
            generation_timing["max_new_tokens"] = float(max_new_tokens)
            generation_timing["input_token_count"] = float(input_len)
            base_generate_kwargs = {
                **inputs,
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
            }
            response, first_token_sec, full_generate_sec = stream_once(base_generate_kwargs)
            parsed = self._parse_response(processor, response)
            generation_timing["first_token_sec"] = first_token_sec
            generation_timing["full_generate_sec"] = full_generate_sec

            if not parsed and os.environ.get("STREAMCHAT_GEMMA4_EMPTY_RETRY", "1").strip() != "0":
                retry_max_new_tokens = int(os.environ.get("STREAMCHAT_GEMMA4_EMPTY_RETRY_MAX_NEW_TOKENS", "384") or "384")
                retry_min_new_tokens = int(os.environ.get("STREAMCHAT_GEMMA4_EMPTY_RETRY_MIN_NEW_TOKENS", "8") or "8")
                retry_kwargs = dict(base_generate_kwargs)
                retry_kwargs["max_new_tokens"] = min(max_new_tokens, max(1, retry_max_new_tokens))
                if retry_min_new_tokens > 0:
                    retry_kwargs["min_new_tokens"] = min(retry_min_new_tokens, int(retry_kwargs["max_new_tokens"]))
                print(
                    "[gemma4][describe_empty_retry] cleaned native audio/video output was empty; "
                    f"retrying max_new_tokens={retry_kwargs['max_new_tokens']} "
                    f"min_new_tokens={retry_kwargs.get('min_new_tokens')} stream=True"
                )
                retry_response, retry_first_token_sec, retry_full_generate_sec = stream_once(retry_kwargs)
                retry_parsed = self._parse_response(processor, retry_response)
                generation_timing["retry_used"] = True
                generation_timing["empty_retry_used"] = True
                generation_timing["retry_streaming"] = True
                generation_timing["initial_first_token_sec"] = first_token_sec
                generation_timing["initial_full_generate_sec"] = full_generate_sec
                generation_timing["retry_first_token_sec"] = retry_first_token_sec
                generation_timing["retry_full_generate_sec"] = retry_full_generate_sec
                generation_timing["full_generate_sec"] = float(full_generate_sec) + float(retry_full_generate_sec)
                generation_timing["first_token_sec"] = (
                    float(full_generate_sec) + float(retry_first_token_sec)
                    if retry_first_token_sec is not None
                    else None
                )
                parsed = retry_parsed
            return parsed

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        response = processor.decode(outputs[0][input_len:], skip_special_tokens=False)
        return self._parse_response(processor, response)

def get_model_backend(name: str) -> ModelBackendAdapter:
    normalized = (name or "longva_qwen").strip().lower()
    registry = {
        LongVAQwenAdapter.backend_name: LongVAQwenAdapter,
        Qwen35Adapter.backend_name: Qwen35Adapter,
        Qwen3OmniAdapter.backend_name: Qwen3OmniAdapter,
        Qwen25OmniAdapter.backend_name: Qwen25OmniAdapter,
        Qwen3OmniVLLMAdapter.backend_name: Qwen3OmniVLLMAdapter,
        Gemma4OmniTFAdapter.backend_name: Gemma4OmniTFAdapter,
    }
    if normalized not in registry:
        raise ValueError(
            f"Unsupported --model-backend={name!r}. Expected one of: {', '.join(sorted(registry))}"
        )
    return registry[normalized]()
