import csv
import gzip
import json
from bisect import bisect_left
from collections import Counter
from collections.abc import Iterator
from itertools import groupby
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory


# Верхние границы групп включены.
WORD_LIMITS = (25, 50, 100)
ARTICLE_LIMITS = (1, 5, 20)
Stratum = tuple[int, int, bool]
Document = dict[str, str]


def judged_ids(raw_dir: Path, split: str) -> set[str]:
    path = raw_dir / "miracl-v1.0-ru/qrels" / f"qrels.miracl-v1.0-ru-{split}.tsv"
    with path.open(encoding="utf-8") as file:
        return {docid for _, _, docid, _ in csv.reader(file, delimiter="\t")}


def read_documents(shards: list[Path]) -> Iterator[Document]:
    for path in shards:
        with gzip.open(path, "rt", encoding="utf-8") as file:
            for line in file:
                yield json.loads(line)


def read_articles(shards: list[Path]) -> Iterator[tuple[str, list[Document]]]:
    # Одна статья может занимать конец одного архива и начало следующего.
    for article_id, rows in groupby(read_documents(shards), lambda row: row["docid"].split("#")[0]):
        yield article_id, list(rows)


def stratum(doc: Document, article_size: int) -> Stratum:
    words = len(doc["text"].split())
    return (
        bisect_left(WORD_LIMITS, words),
        bisect_left(ARTICLE_LIMITS, article_size),
        doc["docid"].endswith("#0"),
    )


def background_quotas(corpus: Counter, pinned: Counter, size: int) -> dict[Stratum, int]:
    total = corpus.total()
    remaining = size - pinned.total()
    if not 0 <= remaining <= total - pinned.total():
        raise ValueError(f"Размер среза должен быть от {pinned.total()} до {total}")
    if not remaining:
        return dict.fromkeys(corpus, 0)

    # Считаем дефицит до доли группы в полном корпусе с учетом закрепленных ID.
    weights = {key: max(0, size * count - total * pinned[key]) for key, count in corpus.items()}
    weight_sum = sum(weights.values())
    quotas = {}
    remainders = {}
    for key, weight in weights.items():
        quotas[key], remainders[key] = divmod(remaining * weight, weight_sum)
    for key in sorted(corpus, key=lambda k: (-remainders[k], k))[:remaining - sum(quotas.values())]:
        quotas[key] += 1
    return quotas


def build_sample(raw_dir: Path, sample_dir: Path, size: int, seed: int) -> dict:
    train = judged_ids(raw_dir, "train")
    dev = judged_ids(raw_dir, "dev")
    pinned = train | dev
    shards = [raw_dir / "miracl-corpus-v1.0-ru" / f"docs-{i}.jsonl.gz" for i in range(20)]

    corpus_counts = Counter()
    pinned_counts = Counter()
    article_ids = set()
    for article_id, docs in read_articles(shards):
        if article_id in article_ids:
            raise ValueError(f"Абзацы статьи {article_id} идут не подряд")
        article_ids.add(article_id)
        for doc in docs:
            if doc["text"].strip():
                key = stratum(doc, len(docs))
                corpus_counts[key] += 1
                if doc["docid"] in pinned:
                    pinned_counts[key] += 1
    if pinned_counts.total() != len(pinned):
        raise ValueError("Число непустых размеченных абзацев не совпало с qrels")

    quotas = background_quotas(corpus_counts, pinned_counts, size)
    rng = Random(seed)
    # Номера фоновых абзацев внутри группы в порядке чтения корпуса.
    positions = {}
    for key in sorted(quotas):
        available = corpus_counts[key] - pinned_counts[key]
        positions[key] = set(rng.sample(range(available), quotas[key]))

    seen = Counter()
    sample_counts = Counter()
    selected = {}
    for _, docs in read_articles(shards):
        for doc in docs:
            if not doc["text"].strip():
                continue
            docid = doc["docid"]
            key = stratum(doc, len(docs))
            if docid not in pinned:
                index = seen[key]
                seen[key] += 1
                if index not in positions[key]:
                    continue
            selected[docid] = doc
            sample_counts[key] += 1

    if not pinned.issubset(selected):
        raise ValueError("Не все закрепленные абзацы найдены")
    if any(sample_counts[k] != pinned_counts[k] + quotas[k] for k in quotas):
        raise ValueError("Число выбранных абзацев не совпало с квотами")
    if len(selected) != size:
        raise ValueError(f"Получено {len(selected)} уникальных абзацев вместо {size}")

    sample_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=sample_dir) as tmp:
        output = Path(tmp)
        ids_path = output / "slice_ids.txt"
        with ids_path.open("w", encoding="utf-8", newline="\n") as ids, (
            output / "passages.jsonl"
        ).open("w", encoding="utf-8", newline="\n") as passages:
            for docid in sorted(selected):
                ids.write(docid + "\n")
                passages.write(json.dumps(selected[docid], ensure_ascii=False) + "\n")

        with (output / "strata.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["words", "article_passages", "first", "corpus", "pinned", "background", "sample"])
            for key in sorted(corpus_counts):
                length, article_size, first = key
                writer.writerow([
                    ("1-25", "26-50", "51-100", "101+")[length],
                    ("1", "2-5", "6-20", "21+")[article_size], int(first),
                    corpus_counts[key], pinned_counts[key], quotas[key], sample_counts[key],
                ])
        for path in output.iterdir():
            path.replace(sample_dir / path.name)

    return {
        "corpus": corpus_counts.total(),
        "corpus_articles": len(article_ids),
        "sample": len(selected),
        "sample_articles": len({docid.split("#")[0] for docid in selected}),
        "train": len(train), "dev": len(dev), "overlap": len(train & dev),
        "pinned": len(pinned), "background": size - len(pinned),
        "max_stratum_diff_pp": max(
            abs(sample_counts[key] / size - count / corpus_counts.total()) * 100
            for key, count in corpus_counts.items()
        ),
        "seed": seed,
    }
