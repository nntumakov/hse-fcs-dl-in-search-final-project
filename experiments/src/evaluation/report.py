import numpy as np
import pandas as pd

from ..data.queries import SEED
from ..evaluation.evaluate import METRICS, summarize
from ..retrieval.run import per_query, records
from ..retrieval.tokenize import tokenize
from .analysis import document_rows, paired, top_docs


def totals(results, split, topics):
    frame = records(results, split)
    if frame.empty or "baseline" not in frame.system.values:
        raise FileNotFoundError(f"Нет базового прогона для {split} в {results / split}")
    frame = frame.set_index("system", drop=False)
    registry = pd.read_csv(results / "runs.csv")
    registered = registry.loc[registry.split == split, "system"]
    if not registered.is_unique or set(registered) != set(frame.index):
        raise ValueError(
            f"Список прогонов {split} в runs.csv отличается от каталогов с результатами"
        )
    expected = {
        "N": 500000,
        "depth": 1000,
        "split": split,
        "n_queries": len(topics),
        "ids": "data/sample/slice_ids.txt",
        "seed": SEED,
        "protocol": "warm10-median3",
    }
    for col in ("corpus", "cpu", "threads", "python"):
        expected[col] = frame.at["baseline", col]
    excluded = {}
    for name in frame.index:
        try:
            for col, value in expected.items():
                if frame.at[name, col] != value:
                    raise ValueError(f"{col}: {frame.at[name, col]} вместо {value}")
            per = per_query(results, split, name)
            if set(per.index) != set(topics) or not per.index.is_unique:
                raise ValueError("Разные множества qid")
            if not (results / split / name / "run.tsv").is_file():
                raise FileNotFoundError("Нет run.tsv")
            for col, value in summarize(per, METRICS).loc[name].items():
                if not np.isclose(frame.at[name, col], value):
                    raise ValueError(f"Не совпала метрика {col}")
                frame.at[name, col] = value
        except (FileNotFoundError, KeyError, ValueError) as error:
            excluded[name] = str(error)
    frame = frame.drop(index=list(excluded))
    frame["index_mib"] = frame.index_bytes / 2**20
    # Для RAM используем максимум пика построения и пика процесса с загруженным индексом.
    frame["peak_mib"] = frame[["build_peak_mib", "process_peak_mib"]].max(axis=1)
    frame["dominated"] = False
    costs = ["p95_ms", "index_mib", "peak_mib"]
    for name, row in frame.iterrows():
        no_worse = (frame[costs] <= row[costs]).all(axis=1) & (
            frame["nDCG@10"] >= row["nDCG@10"]
        )
        better = (frame[costs] < row[costs]).any(axis=1) | (
            frame["nDCG@10"] > row["nDCG@10"]
        )
        frame.loc[name, "dominated"] = bool((no_worse & better).any())
    return frame, pd.Series(excluded, dtype=str, name="reason").rename_axis("system")


def pair_table(results, groups, pairs):
    rows = []
    for factor, control, variant in pairs:
        a, b = [per_query(results, "train", n) for n in (control, variant)]
        masks = {
            "all": None,
            **dict(groups.items()),
            "no_accent": ~groups.accent,
            "baseline_rank_11_100": (a.best_rank > 10) & (a.best_rank <= 100),
        }
        for label, mask in masks.items():
            rows.append(
                dict(
                    factor=factor,
                    control=control,
                    variant=variant,
                    group=label,
                    **paired(a, b, mask),
                )
            )
    return pd.DataFrame(rows)


def bootstrap(a: pd.DataFrame, b: pd.DataFrame, metric: str = "nDCG@10") -> dict:
    report = paired(a, b, metric=metric)
    delta = (b[metric].reindex(a.index) - a[metric]).to_numpy()
    rng = np.random.default_rng(SEED)
    # Берем по 250 выборок, чтобы не хранить все 10 000 сразу.
    batches = []
    for _ in range(40):
        batches.append(rng.choice(delta, (250, len(delta))).mean(axis=1))
    means = np.concatenate(batches)
    report["lo95"], report["hi95"] = np.percentile(means, [2.5, 97.5])
    return report


def error_cases(data, results, topics, rels, baseline, winner, config):
    a, b = [per_query(results, "dev", n) for n in (baseline, winner)]
    delta = (b["nDCG@10"] - a["nDCG@10"]).sort_index()
    order = [
        *delta[delta < 0].sort_values(kind="stable").index,
        *sorted(b.index[b.best_rank > 100]),
        *sorted(b.index[b.best_rank > 10]),
        *b.sort_index().sort_values("nDCG@10", kind="stable").index,
    ]
    ids = list(dict.fromkeys(order))[:5]
    runs = [top_docs(results, "dev", n, 1000, set(ids)) for n in (baseline, winner)]
    rows = []
    needed = set()
    for q in ids:
        pos = sorted(d for d, g in rels[q].items() if g > 0)
        before, after = [r.get(q, []) for r in runs]
        gold = next((d for d in before + after if d in pos), pos[0])
        needed.update(before[:3] + after[:3] + [gold])
        rows.append(
            dict(
                qid=q,
                query=topics[q],
                gold=gold,
                top_before=before[:3],
                top_after=after[:3],
                rank_before=before.index(gold) + 1 if gold in before else None,
                rank_after=after.index(gold) + 1 if gold in after else None,
                delta_ndcg=delta[q],
            )
        )
    docs = document_rows(data, needed)
    for row in rows:
        gold = docs[row["gold"]]
        row.update(gold_title=gold["title"], gold_text=gold["text"])
        for key in ("top_before", "top_after"):
            row[key] = [
                dict(
                    docid=d,
                    title=docs[d]["title"],
                    text=docs[d]["text"],
                    grade=rels[row["qid"]].get(d),
                )
                for d in row[key]
            ]
        top = row["top_after"][0] if row["top_after"] else None
        terms = set(tokenize(row["query"], config.mode, config.accents))
        for label, doc in (("gold", gold), ("top", top)):
            text = (
                ((doc["title"] + " " if config.title else "") + doc["text"])
                if doc
                else ""
            )
            row[label + "_overlap"] = sorted(
                terms.intersection(tokenize(text, config.mode, config.accents))
            )
    return rows
