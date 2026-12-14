import csv
from collections import defaultdict
from pathlib import Path
from random import Random

SEED = 20260605


def read_topics(data: Path, split: str) -> dict[str, str]:
    path = data / "raw/miracl-v1.0-ru/topics" / f"topics.miracl-v1.0-ru-{split}.tsv"
    topics = {}
    with path.open() as file:
        for qid, query in csv.reader(file, delimiter="\t", quoting=csv.QUOTE_NONE):
            if qid in topics:
                raise ValueError(f"Повтор qid {qid}")
            topics[qid] = query
    return topics


def read_split(data: Path, results: Path, split: str) -> tuple[dict, dict]:
    topics = read_topics(data, split)
    path = data / "raw/miracl-v1.0-ru/qrels" / f"qrels.miracl-v1.0-ru-{split}.tsv"
    rels = defaultdict(dict)
    with path.open() as file:
        for qid, _, docid, grade in csv.reader(file, delimiter="\t"):
            rels[qid][docid] = int(grade)
    if split == "train":
        ids = Random(SEED).sample(sorted(topics), 256)
        saved = results / "train_qids.txt"
        if saved.exists():
            if ids != saved.read_text().splitlines():
                raise ValueError("Список train qid отличается от фиксированной выборки")
        else:
            saved.write_text("\n".join(ids) + "\n")
    else:
        ids = sorted(topics)
    if not set(ids) <= rels.keys():
        raise ValueError("Есть запросы без qrels")
    return {q: topics[q] for q in ids}, {q: rels[q] for q in ids}
