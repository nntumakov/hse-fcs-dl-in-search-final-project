import hashlib
import json
import os
import pickle
import platform
import resource
import subprocess
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ..data.queries import SEED, read_split
from ..evaluation.benchmark import benchmark as time_search
from ..evaluation.evaluate import METRICS, evaluate, query_stats, summarize
from .bm25 import BM25Index, Config
from .tokenize import tokenize

DEPTH = 1000


def load_index(data: Path, config: Config) -> tuple[BM25Index, dict]:
    folder = data / "indexes" / config.index_name
    index_path = folder / "index.pkl"
    sources = [Path(__file__).with_name(f) for f in ("bm25.py", "tokenize.py")]
    inputs = [data / "sample" / f for f in ("passages.jsonl", "slice_ids.txt")]
    if (
        not (folder / "index.json").exists()
        or not index_path.exists()
        or index_path.stat().st_mtime < max(p.stat().st_mtime for p in sources + inputs)
    ):
        cmd = [sys.executable, "-m", "src.retrieval.bm25", str(data), config.mode]
        if not config.accents:
            cmd.append("--keep-accents")
        if config.title:
            cmd.append("--title")
        subprocess.run(cmd, check=True, cwd=Path(__file__).resolve().parents[2])
    index = BM25Index()
    with index_path.open("rb") as f:
        index.__dict__.update(pickle.load(f))
    return index, json.loads((folder / "index.json").read_text())


def write_run(path: Path, name: str, run: dict) -> None:
    with path.open("w") as file:
        for qid, ranking in run.items():
            for rank, (doc, score) in enumerate(ranking, 1):
                file.write(f"{qid}\t{doc}\t{rank}\t{score}\t{name}\n")


def read_run(path: Path) -> dict:
    run = {}
    with path.open() as f:
        for line in f:
            qid, doc, rank, score, _ = line.split()
            rows = run.setdefault(qid, [])
            if int(rank) != len(rows) + 1:
                raise ValueError(f"Неверный ранг в {path}")
            rows.append((doc, float(score)))
    return run


def benchmark(index, topics, config, full_sort):
    args = (DEPTH, config.k1, config.b, full_sort)
    run, timing = time_search(topics, lambda query: index.search(query, *args))
    return run, np.array([timing["p50_ms"], timing["p95_ms"]])


def diagnostics(run, topics, qrels, index):
    stats = query_stats(run, qrels, DEPTH).set_index("qid").loc[list(topics)]
    terms = [tokenize(query, index.mode, index.accents) for query in topics.values()]
    stats["unknown"] = [sum(t not in index.vocab for t in tokens) for tokens in terms]
    stats["tokens"] = [len(tokens) for tokens in terms]
    return stats.reset_index()


def code_version() -> str:
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.blake2b(digest_size=8)
    for p in sorted(root.rglob("*.py")):
        digest.update(p.relative_to(root).as_posix().encode())
        digest.update(p.read_bytes())
    return digest.hexdigest()


def measure(
    data: Path,
    results: Path,
    split: str,
    name: str,
    config: Config,
    index: BM25Index,
    index_stats: dict,
    stage: str,
    control: str,
    factor: str,
    full_sort: bool = False,
    phrase_bonus: bool = False,
) -> dict:
    topics, qrels = read_split(data, results, split)
    run, (p50, p95) = benchmark(index, topics, config, full_sort)
    per = evaluate({name: run}, qrels, METRICS).merge(
        diagnostics(run, topics, qrels, index), on="qid"
    )
    summary = summarize(per, METRICS).loc[name].to_dict()
    cpu = next(
        (
            l.split(":", 1)[1].strip()
            for l in Path("/proc/cpuinfo").read_text().splitlines()
            if l.startswith("model name")
        ),
        platform.machine(),
    )
    info = dict(
        system=name,
        stage=stage,
        control=control,
        factor=factor,
        split=split,
        **asdict(config),
        full_sort=full_sort,
        phrase_bonus=phrase_bonus,
        depth=DEPTH,
        seed=SEED,
        n_queries=len(topics),
        code=code_version(),
        corpus="MIRACL-RU v1.0 / sample seed 20260605",
        ids="data/sample/slice_ids.txt",
        python=platform.python_version(),
        cpu=cpu,
        threads=1,
        protocol="warm10-median3",
        packages={
            p: version(p)
            for p in ("numpy", "pandas", "pymorphy3", "pymorphy3-dicts-ru", "PyStemmer")
        },
        p50_ms=p50,
        p95_ms=p95,
        process_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        **index_stats,
        **summary,
    )
    folder = results / split / name
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as temp:
        tmp = Path(temp)
        write_run(tmp / "run.tsv", name, run)
        per.to_csv(tmp / "per_query.csv", index=False)
        (tmp / "run.json").write_text(json.dumps(info, ensure_ascii=False, indent=2))
        for filename in ("run.tsv", "per_query.csv", "run.json"):
            os.replace(tmp / filename, folder / filename)
    return info


def records(results: Path, split: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            json.loads(p.read_text())
            for p in sorted((results / split).glob("*/run.json"))
        ]
    )


def write_registry(results: Path) -> None:
    runs = pd.concat([records(results, "train"), records(results, "dev")])
    columns = ["split", "stage", "system", "control", "factor"]
    with TemporaryDirectory(dir=results) as temp:
        path = Path(temp) / "runs.csv"
        runs[columns].to_csv(path, index=False)
        path.replace(results / path.name)


def choose(frame: pd.DataFrame) -> pd.Series:
    return (
        frame.assign(
            quality=frame["nDCG@10"].round(4),
            complexity=frame["mode"].map({"word": 0, "stem": 1, "lemma": 2}),
            distance=(frame.k1 - 1.5).abs() + (frame.b - 0.75).abs(),
        )
        .sort_values(
            ["quality", "complexity", "distance"],
            ascending=[False, True, True],
            kind="stable",
        )
        .iloc[0]
    )


def config_from(row) -> Config:
    return Config(
        str(row["mode"]),
        bool(row["accents"]),
        bool(row["title"]),
        float(row["k1"]),
        float(row["b"]),
    )


def per_query(results, split, name):
    return pd.read_csv(
        results / split / name / "per_query.csv", dtype={"qid": str}
    ).set_index("qid")
