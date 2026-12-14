import pandas as pd

from .metrics import (
    AveragePrecision,
    JudgedFraction,
    Metric,
    NDCG,
    Recall,
    ReciprocalRank,
)

METRICS = [
    NDCG(10),
    AveragePrecision(),
    ReciprocalRank(10),
    Recall(100),
    JudgedFraction(10),
]


Ranking = list[tuple[str, float]]
Runs = dict[str, dict[str, Ranking]]
Qrels = dict[str, dict[str, int]]


def evaluate(runs: Runs, qrels: Qrels, metrics: list[Metric]) -> pd.DataFrame:
    rows = []
    for system, run in runs.items():
        if run.keys() - qrels.keys():
            raise ValueError("Посторонний qid в выдаче")
        for qid, rels in qrels.items():
            ranking = [doc for doc, score in run.get(qid, [])]
            if len(set(ranking)) != len(ranking):
                raise ValueError(f"Повтор docid у {qid}")
            row = {m.name: m.score(ranking, rels) for m in metrics}
            rows.append(dict(system=system, qid=qid, returned=len(ranking), **row))
    return pd.DataFrame(
        rows, columns=["system", "qid", "returned", *(m.name for m in metrics)]
    )


def summarize(per_query: pd.DataFrame, metrics: list[Metric]) -> pd.DataFrame:
    return (
        per_query.groupby("system")[[m.name for m in metrics]]
        .mean()
        .rename(columns={m.name: m.mean_name for m in metrics})
    )


def query_stats(run: dict, rels: Qrels, depth: int = 1000) -> pd.DataFrame:
    rows = []
    for q, judgments in rels.items():
        docs = [doc for doc, _ in run.get(q, ())]
        positive = {d for d, g in judgments.items() if g > 0}
        articles = {d.partition("#")[0] for d in positive}
        first = next((i for i, d in enumerate(docs, 1) if d in positive), depth + 1)
        top = {d.partition("#")[0] for d in docs[:10]}
        rows.append(
            dict(
                qid=q,
                best_rank=first,
                relevant100=len(positive.intersection(docs[:100])),
                article_hit10=int(bool(articles & top)),
                paragraph_hit10=int(not positive.isdisjoint(docs[:10])),
                articles10=len(top),
            )
        )
    return pd.DataFrame(
        rows,
        columns=[
            "qid",
            "best_rank",
            "relevant100",
            "article_hit10",
            "paragraph_hit10",
            "articles10",
        ],
    )


def evaluate_run(name: str, run: dict, rels: Qrels, depth: int = 1000) -> pd.DataFrame:
    """Считаем метрики и ранги размеченных абзацев для каждого запроса."""
    return evaluate({name: run}, rels, METRICS).merge(
        query_stats(run, rels, depth), on="qid"
    )
