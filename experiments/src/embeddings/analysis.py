from collections import Counter

import numpy as np
import pandas as pd

from ..evaluation.analysis import document_rows
from ..retrieval.dense_search import hits
from ..evaluation.evaluate import METRICS, evaluate_run, summarize
from ..retrieval.exact import ExactIndex


def geometry(vectors, gallery, pairs, queries, topics, rels, row_of):
    sample = np.array(vectors[gallery], copy=True)
    cosine = np.einsum("ij,ij->i", sample[pairs[:, 0]], sample[pairs[:, 1]])
    sample -= sample.mean(axis=0)
    eigen = np.linalg.eigvalsh(sample.T @ sample)[::-1].clip(min=0)
    explained = eigen.cumsum() / eigen.sum()
    stats = {
        f"components_{p}": int(np.searchsorted(explained, p / 100) + 1)
        for p in (50, 90, 95)
    }
    stats.update(
        mean_cos=float(cosine.mean()),
        median_cos=float(np.median(cosine)),
        p95_cos=float(np.percentile(cosine, 95)),
    )
    judgments = []
    for i, q in enumerate(topics):
        for d, g in rels[q].items():
            judgments.append((q, d, g, float(vectors[row_of[d]] @ queries[i])))
    return (
        stats,
        explained,
        pd.DataFrame(judgments, columns=["qid", "docid", "grade", "score"]),
    )


def frequent_docs(data, run):
    counts = Counter(d for hits in run.values() for d, _ in hits[:10])
    frequent = counts.most_common(5)
    docs = document_rows(data, {d for d, _ in frequent})
    return pd.DataFrame(
        [
            dict(docid=d, queries=n, title=docs[d]["title"], text=docs[d]["text"][:300])
            for d, n in frequent
        ]
    )


def layer_vectors(encoder, texts, role, batch, layers=(6, 9, 12)):
    parts = {i: [] for i in layers}
    for start in range(0, len(texts), 512):
        encoded, _, _ = encoder.batches(texts[start : start + 512], role, batch, layers)
        for i in layers:
            parts[i].append(encoded[i])
    return {i: np.concatenate(rows) for i, rows in parts.items()}


def gallery_run(vectors, queries, topics, ids, k=1000):
    index = ExactIndex(vectors)
    return {
        qid: hits(index, query, ids, k)
        for qid, query in zip(topics, queries, strict=True)
    }


def field_metrics(run, rels, name):
    per = evaluate_run(name, run, rels)
    stats = summarize(per, METRICS).loc[name].to_dict()
    stats.update(
        per[["article_hit10", "paragraph_hit10", "articles10"]].mean().to_dict()
    )
    return stats, per.set_index("qid")


def contrast_examples(data, topics, rels, before, after, limit=1):
    rows = []
    for q in topics:
        pos = {d for d, g in rels[q].items() if g > 0}
        ranks = [
            next((i for i, (d, _) in enumerate(run.get(q, ()), 1) if d in pos), 1001)
            for run in (before, after)
        ]
        rows.append((ranks[0] - ranks[1], q, *ranks))
    examples = []
    for label, subset in [
        ("появился", [r for r in rows if r[2] > 100 >= r[3]]),
        ("потерян", [r for r in rows if r[3] > 100 >= r[2]]),
    ]:
        for _, q, first, last in sorted(subset, key=lambda r: (-abs(r[0]), r[1]))[
            :limit
        ]:
            pos = {d for d, g in rels[q].items() if g > 0}
            good = next(
                d for d, _ in (after if first > last else before)[q] if d in pos
            )
            bad = next(
                (
                    d
                    for d, _ in (before if first > last else after).get(q, [])
                    if d not in pos
                ),
                None,
            )
            docs = document_rows(data, {good, bad} - {None})
            examples.append(
                dict(
                    case=label,
                    qid=q,
                    question=topics[q],
                    rank_before=first,
                    rank_after=last,
                    docid=good,
                    answer=docs[good]["text"],
                    other_id=bad,
                    other_grade=rels[q].get(bad),
                    other_text=docs[bad]["text"] if bad else "",
                )
            )
    return examples


def field_examples(delta, text_run, title_run, topics, rels, docs) -> pd.DataFrame:
    """Показываем наибольшее изменение nDCG в каждой группе вопросов."""
    neighbor = []
    for q in topics:
        before = text_run[q][0][0]
        after = title_run[q][0][0]
        articles = {d.partition("#")[0] for d, g in rels[q].items() if g > 0}
        if (
            before != after
            and after.partition("#")[0] in articles
            and rels[q].get(after, 0) == 0
        ):
            neighbor.append(q)
    cases = []
    for label, change in [
        ("заголовок помог", delta[delta > 0]),
        ("соседний абзац", delta.loc[neighbor]),
    ]:
        if change.empty:
            continue
        q = (
            change.abs()
            .sort_index()
            .sort_values(ascending=False, kind="stable")
            .index[0]
        )
        before, after = [r[q][0][0] for r in (text_run, title_run)]
        cases.append(
            dict(
                case=label,
                n=len(change),
                qid=q,
                query=topics[q],
                delta=delta[q],
                before=before,
                after=after,
                title=docs[after]["title"],
                before_text=docs[before]["text"],
                after_text=docs[after]["text"],
                grade_before=rels[q].get(before),
                grade_after=rels[q].get(after),
            )
        )
    return pd.DataFrame(
        cases,
        columns=[
            "case",
            "n",
            "qid",
            "query",
            "delta",
            "before",
            "after",
            "title",
            "before_text",
            "after_text",
            "grade_before",
            "grade_after",
        ],
    )
