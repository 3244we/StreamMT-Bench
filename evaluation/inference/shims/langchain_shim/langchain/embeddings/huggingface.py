from __future__ import annotations

import os
from typing import Any, List

from .base import Embeddings


class _MeanPoolHFEncoder:
    def __init__(self, model_name: str, **kwargs: Any):
        import torch
        import torch.nn.functional as F
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.F = F
        self.device = kwargs.pop("device", None) or ("cuda" if torch.cuda.is_available() else "cpu")
        # Offline-only loading unless HF_HUB_OFFLINE is unset/0 (needed to fetch by Hub ID).
        local_only = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_only)
        self.model = AutoModel.from_pretrained(model_name, local_files_only=local_only)
        self.model.to(self.device)
        self.model.eval()

    def encode(self, texts: Any):
        if isinstance(texts, str):
            single = True
            texts = [texts]
        else:
            single = False
        encoded = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with self.torch.no_grad():
            outputs = self.model(**encoded)
            token_embeddings = outputs.last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
            embeddings = (token_embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            embeddings = self.F.normalize(embeddings, p=2, dim=1)
        embeddings = embeddings.detach().cpu().numpy()
        return embeddings[0] if single else embeddings


class HuggingFaceEmbeddings(Embeddings):
    def __init__(self, model_name: str = "sentence-transformers/all-mpnet-base-v2", **kwargs: Any):
        self.model_name = model_name
        try:
            from sentence_transformers import SentenceTransformer

            self.client = SentenceTransformer(model_name, **kwargs)
            self.backend = "sentence_transformers"
        except Exception as exc:
            print(f"[langchain_shim] SentenceTransformer unavailable ({type(exc).__name__}: {exc}); using HF mean-pooling encoder for {model_name}")
            self.client = _MeanPoolHFEncoder(model_name, **kwargs)
            self.backend = "hf_mean_pool"

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        texts = [text.replace("\n", " ") for text in texts]
        return self.client.encode(texts).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self.client.encode(text.replace("\n", " ")).tolist()
