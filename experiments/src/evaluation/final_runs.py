import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ..utils.memory import peak_rss_mib
from ..data.queries import read_split
from ..retrieval.dense_search import TextSearch, hits, open_index
from ..retrieval.fusion import fuse
from ..retrieval.run import read_run, records, write_run
from .benchmark import benchmark
from .hybrid import hybrid_name


def final_systems(config):
    systems = {}
    for cfg in [*config["exact"], config["ivf"], config["working"]]:
        systems[cfg["system"]] = (cfg, 1)
    cfg = config["working"]
    lex = config["lexical"]["winner"]["system"]
    for alpha in (config["alpha"], config["inner_alpha"]):
        systems[hybrid_name(alpha, lex, cfg["system"])] = (cfg, alpha)
    return systems


def register_runs(results, config, n_test):
    cols = ["split", "stage", "system", "control", "factor", "corpus", "N", "n_queries"]
    full = pd.concat([records(results, split)[cols] for split in ("train", "dev")])
    full["artifact"] = full.split + "/" + full.system + "/run.json"
    diag = results / "diagnostics"
    tables = [full]
    for path in sorted(diag.glob("encode-*.json")):
        report = json.loads(path.read_text())
        model = report["model"]
        batches = pd.DataFrame(report["pilot"])
        tables.append(
            batches.assign(
                split="pilot",
                stage="009",
                system=model + "-batch-" + batches.batch.astype(str),
                control=model,
                factor="batch",
                corpus="pilot_ids",
                N=2048,
                n_queries=0,
                artifact=str(path.relative_to(results)),
            )
        )

    def gallery(names, control, factor, corpus, size, file):
        return pd.DataFrame(
            dict(
                system=names,
                split="pilot",
                stage="011",
                control=control,
                factor=factor,
                corpus=corpus,
                N=size,
                n_queries=256,
                artifact="diagnostics/" + file,
            )
        )

    models = pd.read_csv(diag / "geometry.csv").model
    layers = pd.read_csv(diag / "layers.csv").layer.astype(str)
    fields = pd.read_csv(diag / "fields_20000.csv", index_col=0).index
    tables.append(
        gallery(
            models + "-geometry",
            "same rows",
            "encoder",
            "geometry_ids",
            8192,
            "geometry.csv",
        )
    )
    tables.append(
        gallery(
            "e5-layer-" + layers,
            "e5-layer-12",
            "layer",
            "geometry_ids",
            8192,
            "layers.csv",
        )
    )
    tables.append(
        gallery(
            "e5-" + fields,
            "e5-title-text",
            "document fields",
            "field_ids",
            20000,
            "fields_20000.csv",
        )
    )

    lex = config["lexical"]["winner"]["system"]
    paths = {
        p.parent.name: str(p.relative_to(results))
        for p in (results / "test-b").glob("*/top10.tsv")
    }
    paths.setdefault(lex, "../bm25/test-b/top10.tsv")
    test = pd.Series(paths, name="artifact").rename_axis("system").reset_index()
    tables.append(
        test.assign(
            split="test-b",
            stage="014",
            control=lex,
            factor="frozen top-10",
            corpus=full.corpus.iloc[0],
            N=500000,
            n_queries=n_test,
        )
    )
    pd.concat(tables)[cols + ["artifact"]].to_csv(results / "runs.csv", index=False)


def save_short(results, name, run, topics):
    if run.keys() != topics.keys():
        raise ValueError(f"{name}: qid в test-b расходятся с запросами")
    for q, ranking in run.items():
        docs = [d for d, _ in ranking]
        if len(docs) != len(set(docs)) or len(docs) > 10:
            raise ValueError(f"{q}: ошибочная десятка {name}")
    folder = results / "test-b" / name
    folder.mkdir(parents=True, exist_ok=True)
    write_run(folder / "top10.tsv", name, run)


def save_test_rankings(data, results, config, ids, topics, vectors, left) -> None:
    """Пишем top-10 каждой точной модели и выбранного поиска для разметки."""
    working = config["working"]
    lexical = config["lexical"]["winner"]["system"]
    alpha = config["alpha"]
    cfgs = {cfg["system"]: cfg for cfg in [*config["exact"], working]}
    for name, cfg in cfgs.items():
        index = open_index(data, cfg)
        top, hybrid = {}, {}
        for q, query in vectors[cfg["model"]].items():
            ranking = hits(
                index, query, ids, k=1000 if name == working["system"] else 10
            )
            top[q] = ranking[:10]
            if name == working["system"] and alpha != 1:
                hybrid[q] = fuse(left[q], ranking, alpha, 10)
        save_short(results, name, top, topics)
        if hybrid:
            save_short(results, hybrid_name(alpha, lexical, name), hybrid, topics)


def cell_coverage(index, ids, queries, rels):
    labels = np.empty(len(ids), dtype=np.int32)
    labels[index.rows] = np.repeat(
        np.arange(len(index.centers)), np.diff(index.offsets)
    )
    row_of = {d: i for i, d in enumerate(ids)}
    rows = []
    for q, judgments in rels.items():
        cells = index.cells(queries[q]).tolist()
        for d, grade in judgments.items():
            if grade > 0:
                cell = int(labels[row_of[d]])
                rows.append(
                    dict(
                        qid=q,
                        docid=d,
                        cell=cell,
                        visited=cell in cells,
                        cells=" ".join(map(str, cells)),
                    )
                )
    return pd.DataFrame(rows)


def time_text(data, name):
    results = data.parent / "results/dense"
    bm25 = results.parent / "bm25"
    cfg = json.loads((results / "frozen.json").read_text())
    settings, alpha = final_systems(cfg)[name]
    start = perf_counter()
    search = TextSearch(data, settings, cfg["lexical"]["winner"], alpha)
    init_s = perf_counter() - start
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    rows = []
    for split in ("train", "dev"):
        topics, _ = read_split(data, bm25, split)
        _, timing = benchmark(topics, search.search, keep=False, sync=search.sync)
        rows.append(
            dict(
                split=split,
                system=name,
                init_s=init_s,
                **timing,
                peak_rss_mib=peak_rss_mib(),
                rss_source="VmHWM",
                vram_mib=torch.cuda.max_memory_allocated() / 2**20
                if torch.cuda.is_available()
                else 0,
            )
        )
        meta = results / split / name / "run.json"
        if meta.is_file():
            saved = json.loads(meta.read_text())
            saved.update(
                text_p50_ms=timing["p50_ms"],
                text_p95_ms=timing["p95_ms"],
                text_init_s=init_s,
                text_peak_rss_mib=rows[-1]["peak_rss_mib"],
                text_vram_mib=rows[-1]["vram_mib"],
            )
            with NamedTemporaryFile(mode="w", dir=meta.parent, delete=False) as report:
                json.dump(saved, report, ensure_ascii=False, indent=2)
            Path(report.name).replace(meta)
    path = results / "diagnostics" / f"text-{name}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)


def replay(data, qid):
    results = data.parent / "results/dense"
    cfg = json.loads((results / "frozen.json").read_text())
    working = cfg["working"]
    lex = cfg["lexical"]["winner"]
    name = hybrid_name(cfg["alpha"], lex["system"], working["system"])
    topics, _ = read_split(data, results.parent / "bm25", "dev")
    folder = results.parent / "bm25" if name == lex["system"] else results
    before = read_run(folder / "dev" / name / "run.tsv")[qid][:10]
    after = TextSearch.from_frozen(data, cfg).search(topics[qid], 10)
    if [d for d, _ in before] != [d for d, _ in after]:
        raise ValueError(f"{qid}: изменился порядок top-10 при загрузке {name}")
    np.testing.assert_allclose(
        [s for _, s in before], [s for _, s in after], rtol=0, atol=1e-4
    )
    check = dict(system=name, qid=qid, query=topics[qid], saved=before, replay=after)
    (results / "diagnostics/replay.json").write_text(
        json.dumps(check, ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    data = Path(sys.argv[1])
    if sys.argv[2] == "replay":
        replay(data, sys.argv[3])
    else:
        time_text(data, sys.argv[2])
