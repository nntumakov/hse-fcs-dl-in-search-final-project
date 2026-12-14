import csv
import json
from collections import Counter
from pathlib import Path
from textwrap import shorten

import numpy as np
import pandas as pd

from ..data.sampling import judged_ids, read_documents
from .metrics import NDCG
from .pool import SYSTEMS, pair_id

METRICS = ["nDCG@10", "P@10", "hit@10"]


def read_labels(path: Path, ids: pd.Index) -> pd.DataFrame:
    labels = {}
    with path.open(encoding="utf-8-sig") as file:
        rows = csv.reader(file, delimiter="\t")
        header = next(rows, None)
        if header not in (["pair_id", "label"], ["pair_id", "label", "note"]):
            raise ValueError(f"{path}: нужны pair_id, label и необязательный столбец note")
        for i, row in enumerate(rows, 2):
            if len(row) != len(header) or row[1] not in ("0", "1"):
                raise ValueError(f"{path}, строка {i}: нужны pair_id и метка 0 или 1")
            key, label = row[:2]
            if key in labels or key not in ids:
                raise ValueError(f"{path}: повтор или неизвестный pair_id {key}")
            labels[key] = (int(label), row[2] if len(row) == 3 else "")
    missing = ids.difference(labels.keys())
    if len(missing):
        raise ValueError(f"{path}: нет {len(missing)} меток, первая пропущенная пара {missing[0]}")
    return pd.DataFrame.from_dict(labels, orient="index", columns=["label", "note"]).loc[ids]


def read_judged(folder: Path) -> pd.DataFrame:
    path = folder / "pool_systems.tsv"
    pool = pd.read_csv(path, sep="\t", dtype={"pair_id": str, "qid": str, "docid": str})
    pool = pool.set_index("pair_id", verify_integrity=True)
    if pool.empty or pool[SYSTEMS].isna().all(axis=1).any():
        raise ValueError(f"{path}: нет рангов для одной или нескольких пар")
    for row in pool.itertuples():
        if pair_id(row.qid, row.docid) != row.Index:
            raise ValueError(f"{path}: для {row.Index} не совпадают qid и docid")
    for qid, group in pool.groupby("qid"):
        for name in SYSTEMS:
            if sorted(group[name].dropna()) != list(range(1, 11)):
                raise ValueError(f"{path}: у {name} для {qid} нужны ранги от 1 до 10")

    path = folder / "pool_blind.jsonl"
    with path.open(encoding="utf-8") as file:
        blind = pd.DataFrame(json.loads(line) for line in file)
    blind = blind.set_index("pair_id", verify_integrity=True)
    if set(blind.index) != set(pool.index) or not blind.loc[pool.index, "qid"].equals(pool.qid):
        raise ValueError(f"{path}: пары не совпадают с pool_systems.tsv")
    pool = pool.join(blind[["query", "title", "text"]])
    for judge in ("astra", "sol"):
        labels = read_labels(folder / f"labels_{judge}.tsv", pool.index)
        pool[judge] = labels.label
        pool[f"note_{judge}"] = labels.note
    pool["strict"] = pool.astra & pool.sol
    pool["soft"] = pool.astra | pool.sol
    return pool


def agreement(pool: pd.DataFrame) -> pd.DataFrame:
    observed = (pool.astra == pool.sol).mean()
    a, b = pool.astra.mean(), pool.sol.mean()
    expected = a * b + (1 - a) * (1 - b)
    kappa = (observed - expected) / (1 - expected) if expected < 1 else np.nan
    return pd.DataFrame([dict(pairs=len(pool), agreement=observed, kappa=kappa)])


def judged_scores(pool: pd.DataFrame) -> pd.DataFrame:
    """Идеальную десятку для nDCG выбираем из всего пула вопроса."""
    ndcg = NDCG(10)
    rows = []
    for qid, group in pool.groupby("qid"):
        for name in SYSTEMS:
            ranking = group[name].dropna().sort_values().index.tolist()
            for judge in ("astra", "sol", "strict", "soft"):
                rels = group[judge].to_dict()
                hits = sum(rels[key] for key in ranking)
                rows.append([judge, name, qid, ndcg.score(ranking, rels), hits / 10, int(hits > 0)])
    return pd.DataFrame(rows, columns=["judge", "system", "qid", *METRICS])


def paired_intervals(scores: pd.DataFrame, repeats: int, seed: int) -> pd.DataFrame:
    """В каждом повторе выбираем с возвращением вопросы вместе с оценками обеих систем."""
    qids = sorted(scores.qid.unique())
    rng = np.random.default_rng(seed)
    sample = rng.integers(len(qids), size=(repeats, len(qids)))
    rows = []
    for judge, group in scores.groupby("judge", sort=False):
        paired = group.set_index(["system", "qid"], verify_integrity=True)[METRICS]
        delta = (paired.loc["fusion-0.75"] - paired.loc["e5-exact"]).reindex(qids)
        if delta.isna().any().any():
            raise ValueError(f"{judge}: для части вопросов нет метрик E5 или гибрида")
        means = delta.to_numpy()[sample].mean(axis=1)
        lo, hi = np.percentile(means, [2.5, 97.5], axis=0)
        for metric, diff, lower, upper in zip(delta.columns, delta.mean(), lo, hi):
            rows.append([judge, metric, len(delta), diff, lower, upper])
    return pd.DataFrame(rows, columns=["judge", "metric", "n", "delta", "lo95", "hi95"])


def slice_sources(raw: Path, sample: set[str], pool: pd.DataFrame) -> pd.DataFrame:
    """Считаем абзацы в срезе и пары вопрос-абзац в пуле."""
    pinned = judged_ids(raw, "train") | judged_ids(raw, "dev")
    if not pinned <= sample or not set(pool.docid) <= sample:
        raise ValueError("В slice_ids.txt не хватает абзацев из train, dev или пула")
    rows = []
    for source, docs in [("train/dev", pinned), ("background", sample - pinned)]:
        pairs = pool[pool.docid.isin(docs)]
        rows.append([source, len(docs), len(pairs), pairs.strict.sum(), pairs.soft.sum()])
    return pd.DataFrame(rows, columns=["source", "in_slice", "pairs", "strict", "soft"])


def article_examples(raw: Path, sample: set[str], examples: dict[str, tuple[str, str]]) -> pd.DataFrame:
    """Для выбранных вручную абзацев проверяем фрагмент текста и наличие в срезе."""
    counts = Counter(d.partition("#")[0] for d in sample)
    needed = {docid for docid, _ in examples.values()}
    shards = sorted((raw / "miracl-corpus-v1.0-ru").glob("docs-*.jsonl.gz"))
    docs = {}
    for doc in read_documents(shards):
        if doc["docid"] in needed:
            docs[doc["docid"]] = doc
            if len(docs) == len(needed):
                break

    rows = []
    for qid, (docid, phrase) in examples.items():
        if docid not in docs or phrase not in docs[docid]["text"]:
            raise ValueError(f"{qid}: не найден фрагмент в абзаце {docid} полного корпуса")
        doc = docs[docid]
        start = doc["text"].index(phrase)
        excerpt = shorten(doc["text"][start:], width=140, placeholder="...")
        rows.append([qid, docid, doc["title"], counts[docid.partition("#")[0]], docid in sample, excerpt])
    return pd.DataFrame(rows, columns=["qid", "docid", "title", "article_docs_in_slice", "in_slice", "excerpt"])


def write_disagreements(pool: pd.DataFrame, path: Path) -> None:
    columns = ["pair_id", "qid", "query", "title", "text", "astra", "sol", "note_astra", "note_sol"]
    diff = pool[pool.astra != pool.sol].reset_index()[columns]
    with path.open("w", encoding="utf-8") as file:
        file.write("# Расхождения судей\n\n")
        file.write("| " + " | ".join(columns) + " |\n")
        file.write("| " + " | ".join(["---"] * len(columns)) + " |\n")
        for row in diff.itertuples(index=False):
            cells = [" ".join(str(x).splitlines()).replace("\\", "\\\\").replace("|", "\\|") for x in row]
            file.write("| " + " | ".join(cells) + " |\n")
