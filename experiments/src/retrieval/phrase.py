from bisect import bisect_left

from .bm25 import BM25Index, documents
from .tokenize import tokenize


class PhraseIndex(BM25Index):
    """В первых 100 абзацах добавляем один балл, если совпала хотя бы одна пара соседних слов запроса."""

    @classmethod
    def from_index(cls, base, data, config):
        index = cls()
        index.__dict__.update(base.__dict__)
        index.texts = [
            (doc["title"] + " " if config.title else "") + doc["text"]
            for doc in documents(data / "sample")
        ]
        return index

    def search(self, query, k=1000, k1=1.5, b=0.75, full_sort=False):
        run = super().search(query, max(k, 100), k1, b, full_sort)
        terms = tokenize(query, self.mode, self.accents)
        pairs = set(zip(terms, terms[1:]))
        if not pairs or k <= 0:
            return run[: max(0, k)]
        top = []
        for doc, score in run[:100]:
            words = tokenize(
                self.texts[bisect_left(self.ids, doc)], self.mode, self.accents
            )
            bonus = any(pair in pairs for pair in zip(words, words[1:]))
            top.append((doc, score + int(bonus)))
        top.sort(key=lambda hit: (-hit[1], hit[0]))
        return (top + run[100:])[:k]
