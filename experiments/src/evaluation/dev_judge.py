import json
from hashlib import sha256
from pathlib import Path
from random import Random

import pandas as pd

from .analysis import top_docs
from .judged import agreement, judged_scores, read_labels
from .pool import SYSTEMS, pair_id


def dev_ranks(results: Path, topics: dict, qrels: dict, n_questions: int) -> pd.DataFrame:
    """Сохраняем все qrels выбранных вопросов, включая ответы за пределами десяток."""
    qids = sorted(topics, key=lambda q: sha256(q.encode()).digest())[:n_questions]
    ranks = {q: {doc: {} for doc in qrels[q]} for q in qids}
    for name in SYSTEMS:
        folder, system = ("bm25", "phrase") if name == "bm25" else ("dense", name)
        run = top_docs(results / folder, "dev", system, 10, set(qids))
        for qid in qids:
            docs = run.get(qid, [])
            if len(docs) != 10 or len(set(docs)) != 10:
                raise ValueError(f"{system}/run.tsv: для {qid} нужны 10 разных абзацев")
            for rank, doc in enumerate(docs, 1):
                ranks[qid].setdefault(doc, {})[name] = rank

    rows = []
    for qid, docs in ranks.items():
        for doc, positions in docs.items():
            rows.append(dict(qid=qid, docid=doc, miracl=qrels[qid].get(doc), **positions))
    frame = pd.DataFrame(rows)
    return frame.astype({col: "Int64" for col in [*SYSTEMS, "miracl"]})


def dev_pool(ranks: pd.DataFrame, per_label: int, seed: int) -> pd.DataFrame:
    """Добавляем контроль из всех qrels и перемешиваем его вместе с остальными парами вопроса."""
    rng = Random(seed)
    control = []
    for label in (0, 1):
        known = ranks[ranks.miracl == label].sort_values(["qid", "docid"])
        control.extend(rng.sample(known.index.tolist(), per_label))

    pool = ranks[ranks.miracl.isna() | ranks.index.isin(control)].copy()
    pool["control"] = pool.miracl.notna().astype(int)
    pool["pair_id"] = [pair_id(q, d) for q, d in zip(pool.qid, pool.docid)]
    if not pool.pair_id.is_unique:
        raise ValueError("Повтор pair_id в пуле dev")

    order = []
    for _, group in pool.groupby("qid", sort=False):
        indices = group.sort_values("docid").index.tolist()
        rng.shuffle(indices)
        order.extend(indices)
    columns = ["pair_id", "qid", "docid", *SYSTEMS, "control", "miracl"]
    return pool.loc[order, columns].reset_index(drop=True)


def read_dev_judged(folder: Path, expected: pd.DataFrame) -> pd.DataFrame:
    """Сверяем пары с выдачами и qrels, сопоставляем обе разметки по pair_id."""
    path = folder / "pool_systems.tsv"
    pool = pd.read_csv(path, sep="\t", dtype=expected.dtypes.to_dict()).set_index("pair_id", verify_integrity=True)
    reference = expected.set_index("pair_id")
    if not pool.sort_index().equals(reference.sort_index()):
        raise ValueError(f"{path}: пары, ранги или контроль не совпадают с пулом из 018")

    path = folder / "pool_blind.jsonl"
    with path.open(encoding="utf-8") as file:
        blind = pd.DataFrame(json.loads(line) for line in file).set_index("pair_id", verify_integrity=True)
    if not blind.qid.sort_index().equals(pool.qid.sort_index()):
        raise ValueError(f"{path}: пары не совпадают с pool_systems.tsv")
    pool = pool.join(blind[["query", "title", "text"]])
    for judge in ("astra", "sol"):
        labels = read_labels(folder / f"labels_{judge}.tsv", pool.index)
        pool[judge] = labels.label
        pool[f"note_{judge}"] = labels.note
    pool["strict"] = pool.astra & pool.sol
    pool["soft"] = pool.astra | pool.sol
    return pool


def dev_agreement(pool: pd.DataFrame) -> pd.DataFrame:
    control = pool[pool.control == 1]
    rows = []
    for scope, pairs in [("all", pool), ("unjudged", pool[pool.control == 0]), ("control", control)]:
        rows.append(agreement(pairs).assign(scope=scope, left="astra", right="sol"))
    for judge in ("astra", "sol"):
        pairs = control[[judge, "miracl"]].rename(columns={judge: "astra", "miracl": "sol"})
        rows.append(agreement(pairs).assign(scope="control", left=judge, right="miracl"))
    return pd.concat(rows, ignore_index=True)


def dev_scores(ranks: pd.DataFrame, pool: pd.DataFrame) -> pd.DataFrame:
    """В разметку MIRACL добавляем только пары без исходной оценки."""
    judges = ["astra", "sol", "strict", "soft"]
    frame = ranks.copy()
    # До дополнения у всех четырех вариантов одна и та же разметка MIRACL.
    for judge in judges:
        frame[judge] = frame.miracl.fillna(0).astype(int)
    baseline = judged_scores(frame)
    baseline = baseline[baseline.judge == "strict"].assign(judge="miracl")

    keys = ["qid", "docid"]
    extra = pool[pool.control == 0].set_index(keys)
    frame = frame.set_index(keys)
    frame.loc[extra.index, judges] = extra[judges]
    extended = judged_scores(frame.reset_index())
    extended = extended[extended.judge.isin(["strict", "soft"])]
    return pd.concat([baseline, extended], ignore_index=True)
