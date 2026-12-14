import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from ..data.queries import read_split
from ..embeddings.compression import CompressedIndex, sizes
from ..retrieval.dense_search import hits
from ..retrieval.run import DEPTH
from .benchmark import benchmark
from .dense import save_run
from .evaluate import METRICS, summarize
from .report import bootstrap


def compare(out, sources, pairs):
    rows = []
    for split in ("train", "dev"):
        for name, root in sources.items():
            path = root / split / name / "per_query.csv"
            table = pd.read_csv(path, dtype={"qid": str}, float_precision="round_trip")
            rows.append(table.assign(split=split))
    per = pd.concat(rows, ignore_index=True)
    per.to_csv(out / "per_query.csv", index=False)
    quality = pd.concat({s: summarize(t, METRICS) for s, t in per.groupby("split", sort=False)}, names=["split"])
    quality.to_csv(out / "summary.csv")
    dev = {k: t.set_index("qid").sort_index() for k, t in per[per.split == "dev"].groupby("system")}
    tests = pd.DataFrame([dict(before=a, after=b, **bootstrap(dev[a], dev[b])) for a, b in pairs])
    tests.to_csv(out / "pairs.csv", index=False)
    return quality, tests


def questions(data: Path, split: str):
    topics, rels = read_split(data, data.parent / "results/bm25", split)
    folder = data / "embeddings/e5"
    qids = (folder / f"{split}_qids.txt").read_text().splitlines()
    vectors = np.load(folder / f"{split}.npy")
    if qids != list(topics) or vectors.shape != (len(qids), 768) or vectors.dtype != np.float32:
        raise ValueError(f"{split}: проверьте порядок qid и матрицу вопросов E5")
    return dict(zip(qids, vectors)), rels


def measure(data, cfg, ids, queries, rels, split, stage):
    """На train измеряем поиск от готового запроса, на dev только собираем выдачу."""
    results = data.parent / "results/compress"
    meta = json.loads((data / "embeddings/e5/meta.json").read_text())
    fields = ("device", "revision", "model_id", "fields", "pooling", "role_prefix", "max_length")
    settings = {key: meta[key] for key in fields}
    settings.update(cfg, **sizes(data, cfg))
    index = CompressedIndex(data, cfg)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        start = perf_counter()
        if split == "train":
            run, timing = benchmark(queries, lambda q: hits(index, q, ids))
            settings.update(
                vector_p50_ms=timing["p50_ms"],
                vector_p95_ms=timing["p95_ms"],
                protocol="warm10-median3",
                preliminary=True,
            )
        else:
            run = {qid: hits(index, q, ids) for qid, q in queries.items()}
        settings["search_s"] = perf_counter() - start
    depth = min(cfg.get("candidates", DEPTH), DEPTH)
    if run.keys() != rels.keys() or any(len(ranking) != depth for ranking in run.values()):
        raise ValueError(f"{cfg['system']}: неполная выдача на {split}")
    settings["returned"] = depth
    return save_run(results, split, cfg["system"], run, rels, stage, "fp32", "compression", settings)
