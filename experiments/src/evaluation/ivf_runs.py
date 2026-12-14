import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ..retrieval.dense_search import hits
from ..retrieval.run import DEPTH, read_run
from .benchmark import benchmark
from .dense import save_run
from .evaluate import METRICS, evaluate, summarize


def choose_ivf(train: pd.DataFrame, grid: dict, threshold: float) -> dict:
    base = train[train.method == "exact"].iloc[0]
    faster = train.vector_p95_ms < base["vector_p95_ms"]
    eligible = train[faster & (train.ann100 >= threshold)]
    if eligible.empty:
        winner = base["system"]
    else:
        fastest = eligible.vector_p95_ms.idxmin()
        winner = eligible.loc[fastest, "system"]

    choice = train.set_index("system").loc[winner]
    return dict(
        model="e5",
        system=winner,
        method=choice.method,
        nlist=int(choice.nlist),
        nprobe=int(choice.nprobe),
        threshold=threshold,
        metric="ann100",
        objective="min vector_p95_ms below exact",
        train_queries=int(choice.n_queries),
        grid={str(n): probes for n, probes in grid.items()},
        depth=DEPTH,
        exact_p95_ms=base["vector_p95_ms"],
        train_ann100=float(choice.ann100),
        train_p95_ms=float(choice.vector_p95_ms),
        preliminary=True,
        selected_utc=datetime.now(timezone.utc).isoformat(),
    )


def measure(
    results: Path,
    split: str,
    name: str,
    method: str,
    index,
    ids: list[str],
    queries: dict[str, np.ndarray],
    rels: dict,
    exact: dict,
    index_bytes: int = 0,
    config: dict | None = None,
    read_saved: bool = False,
) -> tuple[dict, dict]:
    """Сравниваем выдачу с первыми 100 документами exact по каждому qid.

    config хранит параметры сжатия. Возвращаем сведения о запуске и выдачу.
    """
    if list(queries) != list(rels) or queries.keys() != exact.keys():
        raise ValueError(f"{name}, {split}: разные qid")
    scanned = dict.fromkeys(queries, len(ids))
    nlist = nprobe = 0
    if hasattr(index, "cells"):
        nlist, nprobe = len(index.centers), index.nprobe
        sizes = np.diff(index.offsets)
        scanned = {qid: int(sizes[index.cells(q)].sum()) for qid, q in queries.items()}

    folder = results / split / name
    if read_saved:
        info = json.loads((folder / "run.json").read_text())
        # Время построения сжатой матрицы меняется от запуска к запуску и на выдачу не влияет.
        saved_config = info["compression"] or {}
        current_config = config or {}
        saved = {key: value for key, value in saved_config.items() if key != "build_s"}
        current = {key: value for key, value in current_config.items() if key != "build_s"}
        if (info["method"], info["nlist"], info["nprobe"], saved) != (method, nlist, nprobe, current):
            raise ValueError(f"{folder}: изменились параметры поиска")
        run = read_run(folder / "run.tsv")
        if list(run) != list(queries):
            raise ValueError(f"{folder}: неверный порядок qid")
    else:
        started = datetime.now(timezone.utc).isoformat()
        with threadpool_limits(limits=1):
            run, timing = benchmark(queries, lambda q: hits(index, q, ids))

    common = {}
    for qid, ranking in run.items():
        if len(ranking) != min(DEPTH, scanned[qid]) or len(exact[qid]) < 100:
            raise ValueError(f"{name}: неполная выдача для {qid}")
        reference = {d for d, _ in exact[qid][:100]}
        common[qid] = len(reference.intersection(d for d, _ in ranking[:100]))

    if read_saved:
        quality = summarize(evaluate({name: run}, rels, METRICS), METRICS).loc[name]
        changed = any(abs(info[m] - value) > 1e-12 for m, value in quality.items())
        if sum(common.values()) != info["neighbors"] or changed:
            raise ValueError(f"{folder}: не воспроизвелись метрики")
        return info, run

    counts = list(scanned.values())
    cfg = dict(
        model="e5", method=method, nlist=nlist, nprobe=nprobe, started_utc=started,
        protocol="warm10-median3", preliminary=True, vector_p50_ms=timing["p50_ms"],
        vector_p95_ms=timing["p95_ms"], scanned_mean=float(np.mean(counts)),
        scanned_p95=float(np.percentile(counts, 95)), fraction=float(np.mean(counts) / len(ids)),
        neighbors=sum(common.values()), ann100=sum(common.values()) / (100 * len(queries)),
        index_bytes=index_bytes, compression=config,
    )
    info = save_run(results, split, name, run, rels, "024", "e5-exact", "IVF", cfg)
    path = results / split / name / "per_query.csv"
    per = pd.read_csv(path, dtype={"qid": str}, float_precision="round_trip")
    per["scanned"] = per.qid.map(scanned)
    per["neighbors"] = per.qid.map(common)
    per["ann100"] = per.neighbors / 100
    per.to_csv(path, index=False)
    return info, run
