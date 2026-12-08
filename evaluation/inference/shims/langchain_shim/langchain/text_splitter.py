from __future__ import annotations

from typing import List

from langchain.docstore.document import Document


class TextSplitter:
    def split_text(self, text: str) -> List[str]:
        return [text]

    def split_documents(self, documents: List[Document]) -> List[Document]:
        out: List[Document] = []
        for doc in documents:
            for piece in self.split_text(doc.page_content):
                out.append(Document(page_content=piece, metadata=dict(doc.metadata)))
        return out


class CharacterTextSplitter(TextSplitter):
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 0, **kwargs):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text: str) -> List[str]:
        if len(text) <= self.chunk_size:
            return [text]
        step = max(1, self.chunk_size - self.chunk_overlap)
        return [text[i : i + self.chunk_size] for i in range(0, len(text), step)]


class RecursiveCharacterTextSplitter(CharacterTextSplitter):
    pass


class NLTKTextSplitter(CharacterTextSplitter):
    pass
