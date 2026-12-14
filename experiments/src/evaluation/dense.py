import json
import platform
import resource
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from ..data.queries import SEED
from ..retrieval.dense_search import hits, open_index
from ..retrieval.run import DEPTH, code_version, write_run
from .benchmark import benchmark
from .evaluate import METRICS, evaluate_run, query_stats as query_stats, summarize


def describe(model, nlist=0, nprobe=0):
    name = f"{model}-ivf-{nlist}-{nprobe}" if nlist else f"{model}-exact"
    return dict(model=model, system=name, nlist=int(nlist), nprobe=int(nprobe))


def save_run(results, split, name, run, rels, stage, control, factor, settings):
    per = evaluate_run(name, run, rels, DEPTH)
    quality = summarize(per, METRICS).loc[name].to_dict()
    info = dict(
        **settings,
        stage=stage,
        control=control,
        factor=factor,
        split=split,
        depth=DEPTH,
        N=500000,
        seed=SEED,
        n_queries=len(rels),
        code=code_version(),
        corpus="MIRACL-RU v1.0 / sample seed 20260605",
        ids="data/sample/slice_ids.txt",
        cpu=next(
            (
                x.split(":", 1)[1].strip()
                for x in Path("/proc/cpuinfo").read_text().splitlines()
                if x.startswith("model name")
            ),
            platform.machine(),
        ),
        threads=1,
        python=platform.python_version(),
        packages={
            p: version(p)
            for p in ("numpy", "torch", "transformers", "scikit-learn", "pandas")
        },
        process_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        **quality,
    )
    info["system"] = name
    folder = results / split / name
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as tmp:
        temp = Path(tmp)
        start = perf_counter()
        write_run(temp / "run.tsv", name, run)
        info["write_run_s"] = perf_counter() - start
        per.to_csv(temp / "per_query.csv", index=False)
        (temp / "run.json").write_text(json.dumps(info, ensure_ascii=False, indent=2))
        (folder / "run.json").unlink(missing_ok=True)
        for filename in ("run.tsv", "per_query.csv", "run.json"):
            (temp / filename).replace(folder / filename)
    return info


def measure_index(
    data, results, split, settings, ids, queries, rels, stage, control, factor
):
    if queries.keys() != rels.keys():
        raise ValueError(f"Разные qid у векторов и qrels для {split}")
    index = open_index(data, settings)
    run, timer = benchmark(queries, lambda q: hits(index, q, ids))
    cfg = dict(
        settings,
        vector_p50_ms=timer["p50_ms"],
        vector_p95_ms=timer["p95_ms"],
        protocol="warm10-median3",
    )
    meta = json.loads(
        (data / "embeddings" / settings["model"] / "meta.json").read_text()
    )
    for key in (
        "revision",
        "model_id",
        "shape",
        "dtype",
        "role_prefix",
        "max_length",
        "pooling",
        "fields",
        "weight_bytes",
        "matrix_bytes",
        "device",
        "build_s",
    ):
        cfg[key] = meta[key]
    cfg["index_bytes"] = 0
    if settings["nlist"]:
        folder = data / "indexes/dense" / settings["model"] / str(settings["nlist"])
        cfg["index_bytes"] = json.loads((folder / "index.json").read_text())[
            "index_bytes"
        ]
        sizes = np.diff(index.offsets)
        scanned = [int(sizes[index.cells(q)].sum()) for q in queries.values()]
        cfg.update(
            scanned_mean=float(np.mean(scanned)),
            scanned_p95=float(np.percentile(scanned, 95)),
        )
    return save_run(
        results, split, settings["system"], run, rels, stage, control, factor, cfg
    )


def coverage(a, b, rels, pairs_path=None):
    rows = []
    pairs = []
    for q, judgments in rels.items():
        pos = {d for d, g in judgments.items() if g > 0}
        left = pos & {d for d, _ in a.get(q, ())[:100]}
        right = pos & {d for d, _ in b.get(q, ())[:100]}
        if pairs_path is not None:
            pairs.extend((q, d, d in left, d in right) for d in sorted(pos))
        rows.append(
            dict(
                qid=q,
                positive=len(pos),
                both=len(left & right),
                only_bm25=len(left - right),
                only_dense=len(right - left),
                neither=len(pos - left - right),
                gained=int(bool(right) and not left),
                lost=int(bool(left) and not right),
                union_recall=len(left | right) / len(pos) if pos else 0,
            )
        )
    if pairs_path is not None:
        pd.DataFrame(pairs, columns=["qid", "docid", "bm25", "dense"]).to_csv(
            pairs_path, index=False
        )
    return pd.DataFrame(rows)


def neighbor_recall(a, b, k):
    values = []
    for q, exact in a.items():
        reference = {d for d, _ in exact[:k]}
        found = {d for d, _ in b.get(q, ())[:k]}
        values.append(len(reference & found) / len(reference) if reference else 0)
    return float(np.mean(values))


def choose_index(grid: pd.DataFrame, exact: pd.Series) -> dict:
    """Сохраняем вариант IVF для сравнения, даже если в гибриде остается exact."""
    enough_neighbors = grid.ann100 >= 0.95
    good_ndcg = grid["nDCG@10"] >= exact["nDCG@10"] - 0.01
    good_recall = grid["Recall@100"] >= exact["Recall@100"] - 0.01
    eligible = grid[enough_neighbors & good_ndcg & good_recall].copy()

    working = exact
    if eligible.empty:
        ordered = grid.sort_values(["ann100", "vector_p95_ms"], ascending=[False, True])
        ivf = ordered.iloc[0]
    else:
        eligible["time_bin"] = eligible.vector_p95_ms.round(1)
        ordered = eligible.sort_values(["time_bin", "index_bytes", "nprobe"])
        ivf = ordered.iloc[0]
        if ivf.vector_p95_ms <= 0.9 * exact.vector_p95_ms:
            working = ivf

    return {
        "working": describe(working.model, working.nlist, working.nprobe),
        "ivf": describe(ivf.model, ivf.nlist, ivf.nprobe),
    }


def choose_weight(table: pd.DataFrame) -> tuple[float, float]:
    """При равном nDCG после округления предпочитаем поиск одной системой."""
    scores = table.assign(
        quality=table["nDCG@10"].round(4),
        interior=~table.alpha.isin([0, 1]),
    )
    ordered = scores.sort_values(
        ["quality", "interior", "alpha"], ascending=[False, True, True]
    )
    best = float(ordered.iloc[0].alpha)
    hybrids = ordered[ordered.interior]
    return best, float(hybrids.iloc[0].alpha)


def choose_encoder(comparison: pd.DataFrame, threshold: float) -> dict:
    """При близком nDCG берем меньшую матрицу документов."""
    quality = comparison["nDCG@10"]
    if quality.max() - quality.min() <= threshold:
        chosen = comparison.matrix_bytes.idxmin()
    else:
        chosen = quality.idxmax()
    return dict(
        model=comparison.at[chosen, "model"],
        system=chosen,
        threshold=threshold,
        ndcg=quality.to_dict(),
    )


def check_full_ivf(index, ids, queries, exact) -> None:
    """Проверяем все строки и точную выдачу при обходе всех ячеек."""
    if not np.array_equal(np.sort(index.rows), np.arange(len(ids))):
        raise ValueError(f"{len(index.centers)}: пропуск или повтор в списках IVF")
    for q in list(queries)[:3]:
        full = hits(index, queries[q], ids)
        if [d for d, _ in full] != [d for d, _ in exact[q]]:
            raise ValueError(
                f"{q}: полный обход {len(index.centers)} ячеек расходится с exact"
            )
        np.testing.assert_allclose(
            [s for _, s in full], [s for _, s in exact[q]], atol=1e-5, rtol=0
        )
