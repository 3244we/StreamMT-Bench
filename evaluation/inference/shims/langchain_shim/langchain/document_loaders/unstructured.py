from __future__ import annotations

from typing import List, Optional

from langchain.docstore.document import Document


class UnstructuredFileLoader:
    def __init__(self, file_path: str, mode: str = "single", **kwargs):
        self.file_path = file_path
        self.mode = mode

    def load(self) -> List[Document]:
        with open(self.file_path, "r", encoding="utf-8") as f:
            text = f.read()
        return [Document(page_content=text, metadata={"source": self.file_path})]

    def load_and_split(self, text_splitter: Optional[object] = None, **kwargs) -> List[Document]:
        docs = self.load()
        if text_splitter is None:
            return docs
        return text_splitter.split_documents(docs)
