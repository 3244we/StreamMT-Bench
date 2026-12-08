from __future__ import annotations

import os
import pickle
import uuid
from typing import List, Tuple

import numpy as np

from langchain.docstore.document import Document


class _Docstore:
    def __init__(self, docs=None):
        self._docs = dict(docs or {})

    def add(self, docs):
        self._docs.update(docs)

    def search(self, doc_id):
        return self._docs[doc_id]


class _NumpyIndex:
    def __init__(self, dim: int, vectors=None):
        self.dim = int(dim)
        if vectors is None:
            self.vectors = np.empty((0, self.dim), dtype=np.float32)
        else:
            arr = np.asarray(vectors, dtype=np.float32)
            self.vectors = arr.reshape((-1, self.dim)) if arr.size else np.empty((0, self.dim), dtype=np.float32)

    def add(self, vectors):
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] != self.dim:
            raise ValueError(f"vector dim mismatch: got {arr.shape[1]}, expected {self.dim}")
        self.vectors = np.concatenate([self.vectors, arr], axis=0)

    def search(self, vectors, k: int):
        query = np.asarray(vectors, dtype=np.float32)
        if query.ndim == 1:
            query = query.reshape(1, -1)
        if self.vectors.shape[0] == 0:
            scores = np.full((query.shape[0], k), np.inf, dtype=np.float32)
            indices = np.full((query.shape[0], k), -1, dtype=np.int64)
            return scores, indices
        distances = ((query[:, None, :] - self.vectors[None, :, :]) ** 2).sum(axis=2)
        order = np.argsort(distances, axis=1)[:, :k]
        scores = np.take_along_axis(distances, order, axis=1)
        if order.shape[1] < k:
            pad = k - order.shape[1]
            order = np.pad(order, ((0, 0), (0, pad)), constant_values=-1)
            scores = np.pad(scores, ((0, 0), (0, pad)), constant_values=np.inf)
        return scores.astype(np.float32), order.astype(np.int64)


def _make_index(dim: int):
    try:
        import faiss

        return faiss.IndexFlatL2(dim)
    except Exception as exc:
        print(f"[langchain_shim] faiss unavailable ({type(exc).__name__}: {exc}); using numpy vector index")
        return _NumpyIndex(dim)


class FAISS:
    def __init__(self, embedding, index, docstore, index_to_docstore_id):
        self.embedding = embedding
        self.embedding_function = embedding.embed_query
        self.index = index
        self.docstore = docstore
        self.index_to_docstore_id = index_to_docstore_id

    @classmethod
    def from_documents(cls, documents: List[Document], embedding):
        texts = [doc.page_content for doc in documents]
        vectors = np.asarray(embedding.embed_documents(texts), dtype=np.float32)
        index = _make_index(vectors.shape[1])
        index.add(vectors)
        ids = {i: str(uuid.uuid4()) for i in range(len(documents))}
        docstore = _Docstore({ids[i]: doc for i, doc in enumerate(documents)})
        return cls(embedding, index, docstore, ids)

    @classmethod
    def load_local(cls, folder_path: str, embedding):
        index_npy = os.path.join(folder_path, "index.npy")
        if os.path.exists(index_npy):
            vectors = np.load(index_npy)
            index = _NumpyIndex(vectors.shape[1] if vectors.ndim == 2 and vectors.shape[1] else 1, vectors)
        else:
            import faiss

            index = faiss.read_index(os.path.join(folder_path, "index.faiss"))
        with open(os.path.join(folder_path, "index.pkl"), "rb") as f:
            docstore, index_to_docstore_id = pickle.load(f)
        if not isinstance(docstore, _Docstore):
            docstore = _Docstore(getattr(docstore, "_dict", getattr(docstore, "_docs", {})))
        return cls(embedding, index, docstore, index_to_docstore_id)

    def save_local(self, folder_path: str) -> None:
        os.makedirs(folder_path, exist_ok=True)
        if isinstance(self.index, _NumpyIndex):
            np.save(os.path.join(folder_path, "index.npy"), self.index.vectors)
        else:
            import faiss

            faiss.write_index(self.index, os.path.join(folder_path, "index.faiss"))
        with open(os.path.join(folder_path, "index.pkl"), "wb") as f:
            pickle.dump((self.docstore, self.index_to_docstore_id), f)

    def add_documents(self, documents: List[Document]):
        texts = [doc.page_content for doc in documents]
        vectors = np.asarray(self.embedding.embed_documents(texts), dtype=np.float32)
        start = len(self.index_to_docstore_id)
        self.index.add(vectors)
        for offset, doc in enumerate(documents):
            doc_id = str(uuid.uuid4())
            self.index_to_docstore_id[start + offset] = doc_id
            self.docstore.add({doc_id: doc})

    def similarity_search_with_score(self, query: str, k: int = 4) -> List[Tuple[Document, float]]:
        vector = np.asarray([self.embedding_function(query)], dtype=np.float32)
        scores, indices = self.index.search(vector, k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            doc_id = self.index_to_docstore_id[int(idx)]
            results.append((self.docstore.search(doc_id), float(score)))
        return results
