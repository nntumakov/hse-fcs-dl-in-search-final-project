import json
from functools import cache

import numpy as np

from ..embeddings.encode import Encoder
from ..embeddings.store import matrix, sample_ids
from ..evaluation.final_cost import systems, vector_index
from .exact import ExactIndex
from .ivf import IVFIndex
from .phrase import PhraseIndex
from .run import DEPTH, config_from, load_index
from .fusion import fuse


def open_index(data, settings):
    """Для сжатых матриц (folder) и блочного IVF используем загрузку из замеров."""
    if "folder" in settings or settings.get("method") == "blocks":
        return vector_index(data, settings)[0]
    if settings["nlist"]:
        return IVFIndex.load(
            data, settings["model"], settings["nlist"], settings["nprobe"]
        )
    return ExactIndex(matrix(data, settings["model"]))


def lexical_search(data, settings):
    cfg = config_from(settings)
    index, _ = load_index(data, cfg)
    if settings["phrase_bonus"]:
        index = PhraseIndex.from_index(index, data, cfg)
    return lambda text, k: index.search(text, k, cfg.k1, cfg.b)


def hits(index, query, ids, k=DEPTH):
    rows, scores = index.search(query, k)
    return [(ids[i], score) for i, score in zip(rows.tolist(), scores.tolist())]


@cache
def passage_offsets(data):
    path = data / "indexes/passage_offsets.npy"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with (data / "sample/passages.jsonl").open("rb") as f:
            lengths = np.fromiter(map(len, f), dtype=np.int64)
        np.save(path, np.r_[0, lengths[:-1].cumsum()])
    return dict(zip(sample_ids(data), np.load(path)))


def passages(data, ranking):
    """Возвращаем абзацы в порядке выдачи."""
    offsets = passage_offsets(data)
    docs = []
    with (data / "sample/passages.jsonl").open("rb") as f:
        for docid, _ in ranking:
            f.seek(offsets[docid])
            docs.append(json.loads(f.readline()))
    return docs


class TextSearch:
    """Поиск по тексту с загруженными весами и индексами."""

    def __init__(self, data, settings, lexical=None, alpha=1.0):
        self.alpha = alpha
        self.lexical = lexical_search(data, lexical) if alpha < 1 else None
        if alpha > 0:
            self.ids = sample_ids(data)
            self.encoder = Encoder(data, settings["model"])
            self.index = open_index(data, settings)

    @classmethod
    def from_frozen(cls, data, config):
        """Загружаем вариант поиска, выбранный на train."""
        return cls(
            data, config["working"], config["lexical"]["winner"], config["alpha"]
        )

    @classmethod
    def from_system(cls, data, name):
        """Загружаем настройки по имени системы из таблицы сравнения."""
        group = "hybrid_ivf" if name.startswith("fusion-ivf-") else None
        _, settings, lexical, alpha = systems(data.parent / "results", group)[name]
        return cls(data, settings, lexical, alpha)

    def sync(self):
        if self.alpha > 0:
            self.encoder.sync()

    def search(self, text, k=1000):
        depth = max(k, 1000) if 0 < self.alpha < 1 else k
        left = self.lexical(text, depth) if self.lexical is not None else []
        if self.alpha == 0:
            return left
        query = self.encoder.encode([text], "query", batch_size=1)[0]
        right = hits(self.index, query, self.ids, depth)
        return fuse(left, right, self.alpha, k)
