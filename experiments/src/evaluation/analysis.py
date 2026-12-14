import json
from bisect import bisect_left
from pathlib import Path

import numpy as np
import pandas as pd

from ..retrieval.run import config_from, per_query, records
from ..retrieval.tokenize import tokenize


def document_rows(data: Path, ids: set) -> dict:
    docs = {}
    with (data / "sample/passages.jsonl").open() as f:
        for line in f:
            doc = json.loads(line)
            if doc["docid"] in ids:
                docs[doc["docid"]] = doc
                if len(docs) == len(ids):
                    break
    return docs


def query_groups(topics, index) -> pd.DataFrame:
    rows = []
    for qid, query in topics.items():
        terms = tokenize(query)
        rows.append(
            dict(
                qid=qid,
                accent="\u0301" in query,
                short=len(terms) <= 2,
                digit_or_dash=any(c.isdigit() or c == "-" for c in query),
                oov=any(t not in index.vocab for t in terms),
            )
        )
    return pd.DataFrame(rows).set_index("qid")


def positive_lengths(data, qrels) -> pd.DataFrame:
    rows = [(q, d) for q, rels in qrels.items() for d, g in rels.items() if g > 0]
    docs = document_rows(data, {d for q, d in rows})
    pairs = pd.DataFrame(rows, columns=["qid", "docid"])
    pairs["words"] = [len(docs[d]["text"].split()) for d in pairs.docid]
    pairs["quartile"] = pd.qcut(pairs.words, 4, labels=["Q1", "Q2", "Q3", "Q4"])
    return pairs


def top_docs(results, split, name, k, qids=None) -> dict:
    docs = {}
    with (results / split / name / "run.tsv").open() as file:
        for line in file:
            q, doc, rank, _, _ = line.split()
            if int(rank) <= k and (qids is None or q in qids):
                docs.setdefault(q, []).append(doc)
    return docs


def paired(a: pd.DataFrame, b: pd.DataFrame, mask=None, metric="nDCG@10") -> dict:
    if not a.index.is_unique or set(a.index) != set(b.index):
        raise ValueError("Разные множества qid")
    b = b.reindex(a.index)
    if mask is not None:
        a, b = a[mask], b[mask]
    delta = b[metric] - a[metric]
    return dict(
        n=len(delta),
        delta_ndcg=(b["nDCG@10"] - a["nDCG@10"]).mean(),
        delta_recall=(b["Recall@100"] - a["Recall@100"]).mean(),
        wins=int((delta > 0).sum()),
        ties=int((delta == 0).sum()),
        losses=int((delta < 0).sum()),
    )


def token_example(data, results, topics, rels, name, mask=None):
    base = per_query(results, "train", "baseline")
    change = per_query(results, "train", name).best_rank - base.best_rank
    if mask is not None:
        change = change[mask]
    changed = change[change != 0].abs().sort_values(ascending=False)
    if changed.empty:
        return {"наблюдение": "Ранг первого ответа сохранился"}
    q = changed.index[0]
    cfg = config_from(records(results, "train").set_index("system").loc[name])
    ids = {d for d, g in rels[q].items() if g > 0}
    docs = document_rows(data, ids)
    run = top_docs(results, "train", name, 1000, {q}).get(q, [])
    d = next((d for d in run if d in ids), sorted(ids)[0])

    def overlaps(mode, accents):
        query = tokenize(topics[q], mode, accents)
        terms = set(tokenize(docs[d]["text"], mode, accents))
        return " ".join(query), " ".join(t for t in query if t in terms)

    return dict(
        qid=q,
        query=topics[q],
        docid=d,
        baseline=overlaps("word", True),
        variant=overlaps(cfg.mode, cfg.accents),
        delta_best_rank=int(change[q]),
    )


def length_recall(pairs, results, name):
    ranking = top_docs(results, "train", name, 100)
    found = {q: set(docs) for q, docs in ranking.items()}
    frame = pairs.assign(
        hit=[d in found.get(q, ()) for q, d in zip(pairs.qid, pairs.docid)]
    )
    return frame.groupby("quartile", observed=True).hit.agg(["size", "mean"])


def term_example(index, query, docs, configs):
    rows = []
    for doc in docs:
        row = bisect_left(index.ids, doc)
        for term in dict.fromkeys(tokenize(query, index.mode, index.accents)):
            if term not in index.vocab:
                continue
            ids, tf = index.postings(term)
            i = np.searchsorted(ids, row)
            if i >= len(ids) or ids[i] != row:
                continue
            values = {
                f"k1={cfg.k1}, b={cfg.b}": index.contributions(term, cfg.k1, cfg.b)[1][
                    i
                ]
                for cfg in configs
            }
            rows.append(
                dict(
                    docid=doc,
                    term=term,
                    tf=int(tf[i]),
                    df=len(ids),
                    idf=np.log1p((len(index.ids) - len(ids) + 0.5) / (len(ids) + 0.5)),
                    dl=int(index.lengths[row]),
                    **values,
                )
            )
    return pd.DataFrame(rows)
