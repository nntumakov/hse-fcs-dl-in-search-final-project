import csv
import json
from hashlib import sha256
from pathlib import Path
from random import Random

import pandas as pd

from ..data.queries import read_topics
from ..data.sampling import read_documents
from ..retrieval.run import read_run
from ..utils.path import data_dir

SYSTEMS = ["bm25", "e5-exact", "minilm-exact", "fusion-0.75"]


def test_inputs(raw: Path) -> tuple[dict[str, str], list[Path]]:
    """Читаем test-b из локальной копии MIRACL-RU или из каталогов ноутбука 001."""
    path = raw / "meta/topics.miracl-v1.0-ru-test-b.tsv"
    if path.is_file():
        corpus = raw / "corpus"
        topics = {}
        with path.open(encoding="utf-8") as file:
            for qid, query in csv.reader(file, delimiter="\t", quoting=csv.QUOTE_NONE):
                if qid in topics:
                    raise ValueError(f"{path}: повтор qid {qid}")
                topics[qid] = query
    else:
        corpus = raw / "miracl-corpus-v1.0-ru"
        topics = read_topics(raw.parent, "test-b")
    return topics, [corpus / f"docs-{i}.jsonl.gz" for i in range(20)]


def pair_id(qid: str, docid: str) -> str:
    return sha256(f"{qid}\t{docid}".encode()).hexdigest()[:16]


def pool_ranks(results: Path, topics: dict, qids: list[str], seed: int) -> pd.DataFrame:
    """Перемешиваем вопросы и отдельно абзацы каждого вопроса."""
    ranks = {q: {} for q in qids}
    for name in SYSTEMS:
        folder = "bm25/test-b" if name == "bm25" else f"dense/test-b/{name}"
        path = results / folder / "top10.tsv"
        run = read_run(path)
        if run.keys() != topics.keys():
            raise ValueError(f"{path}: набор qid отличается от test-b")
        for qid, ranking in run.items():
            if len(ranking) != 10 or len({doc for doc, _ in ranking}) != 10:
                raise ValueError(f"{path}: для {qid} нужны 10 разных абзацев")
            if qid in ranks:
                for rank, (docid, _) in enumerate(ranking, 1):
                    ranks[qid].setdefault(docid, {})[name] = rank

    rng = Random(seed)
    order = qids.copy()
    rng.shuffle(order)
    rows = []
    for qid in order:
        docs = sorted(ranks[qid])
        rng.shuffle(docs)
        for docid in docs:
            rows.append(dict(pair_id=pair_id(qid, docid), qid=qid, docid=docid, **ranks[qid][docid]))
    pool = pd.DataFrame(rows, columns=["pair_id", "qid", "docid", *SYSTEMS])
    if not pool.pair_id.is_unique:
        raise ValueError("Повтор pair_id в пуле")
    return pool.astype({name: "Int64" for name in SYSTEMS})


def write_pool(pool: pd.DataFrame, topics: dict, shards: list[Path], out: Path) -> None:
    needed = set(pool.docid)
    docs = {}
    for doc in read_documents(shards):
        docid = doc["docid"]
        if docid in needed:
            if docid in docs or not doc["title"].strip() or not doc["text"].strip():
                raise ValueError(f"Повтор или пустой заголовок или текст у {docid}")
            docs[docid] = doc
    missing = needed - docs.keys()
    if missing:
        raise ValueError(f"В корпусе нет {len(missing)} абзацев, первый из них {min(missing)}")

    out.mkdir(parents=True, exist_ok=True)
    with (out / "pool_blind.jsonl").open("w", encoding="utf-8") as file:
        for row in pool.itertuples():
            doc = docs[row.docid]
            pair = dict(pair_id=row.pair_id, qid=row.qid, query=topics[row.qid], title=doc["title"], text=doc["text"])
            file.write(json.dumps(pair, ensure_ascii=False) + "\n")
    pool.to_csv(out / "pool_systems.tsv", sep="\t", index=False)


def write_graded(results: Path):
    """Объединяем ранги шести систем и оценки двух судей по шкале 0-2."""
    out = results / "judge/graded"
    base = pd.read_csv(out.parent / "pool_systems.tsv", sep="\t")
    ivf = pd.read_csv(results / "compress/hybrid_ivf/pool_systems.tsv", sep="\t")
    pool = base.merge(ivf, how="outer", on=["pair_id", "qid", "docid"]).set_index("pair_id")
    for judge in ["astra", "sol"]:
        path = out / f"labels_{judge}.tsv"
        if path.exists():
            labels = pd.read_csv(path, sep="\t", index_col="pair_id").label
        else:
            labels = pd.read_csv(out / "pool.csv", index_col="pair_id")[judge]
        pool[judge] = labels.loc[pool.index]
    pool.rename(columns={"bm25": "phrase"}).to_csv(out / "pool.csv", float_format="%.0f")


if __name__ == "__main__":
    write_graded(data_dir().parent / "results")
