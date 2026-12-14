import argparse
import json
import math
import pickle
import resource
from array import array
from collections import Counter
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .tokenize import tokenize


@dataclass(frozen=True)
class Config:
    mode: str = "word"
    accents: bool = True
    title: bool = False
    k1: float = 1.5
    b: float = 0.75

    @property
    def index_name(self) -> str:
        return f"{self.mode}-{'clean' if self.accents else 'accent'}-{'both' if self.title else 'text'}"


class BM25Index:
    @classmethod
    def build(cls, documents, config: Config) -> "BM25Index":
        index = cls()
        index.mode, index.accents = config.mode, config.accents
        index.ids = []
        index.vocab = {}
        postings = []
        lengths = array("I")
        for i, doc in enumerate(documents):
            docid = doc["docid"]
            if index.ids and docid <= index.ids[-1]:
                raise ValueError(f"Нарушен порядок docid: {docid}")
            index.ids.append(docid)
            text = doc["title"] + " " + doc["text"] if config.title else doc["text"]
            tokens = tokenize(text, config.mode, config.accents)
            lengths.append(len(tokens))
            for term, tf in Counter(tokens).items():
                number = index.vocab.get(term)
                if number is None:
                    number = len(postings)
                    index.vocab[term] = number
                    postings.append(array("I"))
                postings[number].extend((i, tf))

        # Номер абзаца и tf лежат рядом. offset задает границы списка терма.
        index.offset = np.zeros(len(postings) + 1, dtype=np.int64)
        index.offset[1:] = np.cumsum([len(p) // 2 for p in postings])
        index.pairs = np.empty((index.offset[-1], 2), dtype=np.uint32)
        for i, posting in enumerate(postings):
            index.pairs[index.offset[i] : index.offset[i + 1]] = np.frombuffer(
                posting, np.uint32
            ).reshape(-1, 2)
        index.lengths = np.asarray(lengths)
        index.avgdl = index.lengths.mean() if len(lengths) else 0
        return index

    def postings(self, term: str):
        i = self.vocab[term]
        return self.pairs[self.offset[i] : self.offset[i + 1]].T

    def contributions(self, term: str, k1: float, b: float):
        rows, tf = self.postings(term)
        df = len(rows)
        idf = math.log1p((len(self.ids) - df + 0.5) / (df + 0.5))
        weight = (
            tf * (k1 + 1) / (tf + k1 * (1 - b + b * self.lengths[rows] / self.avgdl))
        )
        return rows, idf * weight

    def search(
        self,
        query: str,
        k: int = 1000,
        k1: float = 1.5,
        b: float = 0.75,
        full_sort: bool = False,
    ) -> list[tuple[str, float]]:
        scores = np.zeros(len(self.ids))
        for term in dict.fromkeys(tokenize(query, self.mode, self.accents)):
            if term in self.vocab:
                rows, weights = self.contributions(term, k1, b)
                scores[rows] += weights
        candidates = np.flatnonzero(scores)
        if k <= 0:
            return []
        if not full_sort and len(candidates) > k:
            values = scores[candidates]
            boundary = np.partition(values, len(values) - k)[-k]
            above = candidates[values > boundary]
            tied = candidates[values == boundary][: k - len(above)]
            candidates = np.concatenate((above, tied))
        order = np.lexsort((candidates, -scores[candidates]))[:k]
        return [(self.ids[i], float(scores[i])) for i in candidates[order]]


def documents(sample: Path):
    with (
        (sample / "passages.jsonl").open() as docs,
        (sample / "slice_ids.txt").open() as ids,
    ):
        for record, line in zip_longest(docs, ids):
            if record is None or line is None:
                raise ValueError("Разное число абзацев и ID")
            doc = json.loads(record)
            if doc["docid"] != line.rstrip():
                raise ValueError("ID абзаца не совпал со списком среза")
            yield doc


def build_files(data: Path, config: Config) -> None:
    target = data / "indexes" / config.index_name
    target.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target) as temp:
        start = perf_counter()
        index = BM25Index.build(documents(data / "sample"), config)
        if len(index.ids) != 500_000:
            raise ValueError("Ожидался полный срез в 500000 абзацев")
        path = Path(temp) / "index.pkl"
        with path.open("wb") as file:
            pickle.dump(index.__dict__, file, protocol=5)
        stats = dict(
            build_s=perf_counter() - start,
            index_bytes=path.stat().st_size,
            build_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            vocabulary=len(index.vocab),
            N=len(index.ids),
            avgdl=index.avgdl,
        )
        path.replace(target / path.name)
        meta = Path(temp) / "index.json"
        meta.write_text(json.dumps(stats))
        meta.replace(target / meta.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("mode", choices=["word", "stem", "lemma"])
    parser.add_argument("--keep-accents", action="store_true")
    parser.add_argument("--title", action="store_true")
    args = parser.parse_args()
    build_files(args.data, Config(args.mode, not args.keep_accents, args.title))
