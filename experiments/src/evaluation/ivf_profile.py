from time import perf_counter

import numpy as np
import pandas as pd

from ..retrieval.exact import top_rows
from ..retrieval.run import DEPTH
from .benchmark import benchmark


def profile_search(index, query, ids, count=None, k=DEPTH, block_size=32768):
    """Замеряем этапы поиска IVF. Если задан count, берем первые count строк матрицы подряд."""
    start = perf_counter()
    candidates = None
    centers = select = 0.0
    if count is None:
        distances = index.norms - 2 * (index.centers @ query)
        middle = perf_counter()
        cells = distances.argsort(kind="stable")[: index.nprobe]
        candidates = np.concatenate(
            [index.rows[index.offsets[i] : index.offsets[i + 1]] for i in cells]
        )
        count = len(candidates)
        centers = middle - start
        select = perf_counter() - middle

    copy = multiply = top = 0.0
    hits, values = [], []
    for left in range(0, count, block_size):
        right = min(left + block_size, count)
        if candidates is None:
            rows = np.arange(left, right, dtype=np.int32)
            vectors = index.matrix[left:right]
        else:
            rows = candidates[left:right]
            before = perf_counter()
            vectors = index.matrix[rows]
            copy += perf_counter() - before
        before = perf_counter()
        scores = np.einsum("ij,j->i", vectors, query)
        middle = perf_counter()
        rows, scores = top_rows(rows, scores, k)
        hits.append(rows)
        values.append(scores)
        multiply += middle - before
        top += perf_counter() - middle

    before = perf_counter()
    rows, scores = top_rows(np.concatenate(hits), np.concatenate(values), k)
    top += perf_counter() - before
    ranking = [(ids[i], score) for i, score in zip(rows.tolist(), scores.tolist())]
    total = perf_counter() - start
    other = total - centers - select - copy - multiply - top
    times = dict(centers=centers, select=select, copy=copy, multiply=multiply, top=top, other=other, total=total)
    return ranking, dict(scanned=count, **{name + "_ms": 1000 * t for name, t in times.items()})


def profile_queries(index, queries, ids, reference):
    """Для каждого запроса сравниваем время поиска по спискам IVF и по такому же числу строк подряд."""
    sizes = np.diff(index.offsets)
    counts = {qid: int(sizes[index.cells(q)].sum()) for qid, q in queries.items()}
    rows = []
    for method in ("ivf", "exact_prefix"):
        def search(qid):
            count = counts[qid] if method == "exact_prefix" else None
            ranking, timing = profile_search(index, queries[qid], ids, count)
            rows.append(dict(method=method, qid=qid, **timing))
            return ranking

        run, _ = benchmark({qid: qid for qid in queries}, search)
        if method == "ivf" and run != reference:
            raise ValueError("Выдача при замере этапов не совпала с исходным IVF")
    frame = pd.DataFrame(rows)
    frame["pass"] = frame.groupby(["method", "qid"]).cumcount(ascending=False)
    frame = frame[frame["pass"] < 3].copy()
    frame["pass"] = 3 - frame["pass"]
    return frame


def scan_curve(index, ids, queries, exact):
    """Для каждого соседа из точной выдачи определяем, каким по счету IVF просмотрит его список."""
    sizes = np.diff(index.offsets)
    nlist = len(sizes)
    cell = np.empty(len(ids), dtype=np.int32)
    cell[index.rows] = np.repeat(np.arange(nlist), sizes)
    cell_by_id = dict(zip(ids, cell))
    order = np.array([index.cells(q) for q in queries.values()])
    if order.shape[1] != nlist:
        raise ValueError("Для расчета кривой нужны все списки")
    scanned = sizes[order].cumsum(axis=1)
    target = np.array([[cell_by_id[d] for d, _ in exact[qid][:100]] for qid in queries])
    ranks = np.take_along_axis(order.argsort(axis=1), target, axis=1)
    count = np.bincount(ranks.ravel(), minlength=nlist).cumsum()
    return pd.DataFrame(dict(
        nlist=nlist, nprobe=np.arange(1, nlist + 1), scanned_mean=scanned.mean(axis=0),
        scanned_p95=np.percentile(scanned, 95, axis=0), fraction=scanned.mean(axis=0) / len(ids),
        neighbors=count, ann100=count / target.size,
    ))
