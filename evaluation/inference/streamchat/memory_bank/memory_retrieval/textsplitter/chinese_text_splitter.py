from langchain.text_splitter import CharacterTextSplitter
import re
from typing import List


class ChineseTextSplitter(CharacterTextSplitter):
    def __init__(self, pdf: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.pdf = pdf

    def split_text(self, text: str) -> List[str]:
        if self.pdf:
            text = re.sub(r"\n{3,}", "\n", text)
            text = re.sub('\s', ' ', text)
            text = text.replace("\n\n", "")
        # Sentence-end punctuation (small-form/full-width period, semicolon, question and exclamation marks, CJK full stop, ASCII ?.!) optionally followed by up to 2 closing quotes/brackets, or a lookahead for opening quotes/brackets or end of text.
        sent_sep_pattern = re.compile('([\ufe52\ufe54\ufe56\ufe57\uff0e\u3002\uff01\uff1f?.!]["\u2019\u201d\u300d\u300f]{0,2}|(?=["\u2018\u201c\u300c\u300e]{1,2}|$))')  # del full-width colon and semicolon
        sent_list = []
        for ele in sent_sep_pattern.split(text):
            if sent_sep_pattern.match(ele) and sent_list:
                sent_list[-1] += ele
            elif ele:
                sent_list.append(ele)
        return sent_list


