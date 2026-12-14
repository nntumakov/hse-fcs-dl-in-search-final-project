import json

import pandas as pd

from ..retrieval.run import records
from .final_runs import final_systems


def costs(data, results, bm25, cfg):
    timings = pd.read_csv(results / "diagnostics/text_latency.csv").set_index(
        ["split", "system"]
    )
    systems = final_systems(cfg)
    lex = cfg["lexical"]["winner"]["system"]
    downloads = pd.read_csv(results / "diagnostics/download.csv").set_index("model")
    mapping_bytes = (data / "sample/slice_ids.txt").stat().st_size
    costs = []
    for split in ("train", "dev"):
        runs = records(results, split).set_index("system")
        bm = records(bm25, split).set_index("system")
        for name in dict.fromkeys(
            [cfg["lexical"]["baseline"]["system"], lex, *systems]
        ):
            row = bm.loc[name] if name in bm.index else runs.loc[name]
            bm_bytes = weight_bytes = matrix_bytes = index_bytes = passage_bytes = 0
            tokenizer_bytes = id_bytes = 0
            vector_p50 = vector_p95 = None
            if name in bm.index:
                t = row
                bm_bytes = row.index_bytes
                passage_bytes = (
                    (data / "sample/passages.jsonl").stat().st_size
                    if row.phrase_bonus
                    else 0
                )
                ref = runs.loc[cfg["working"]["system"]]
                if (row.cpu, row.threads, row.depth) != (
                    ref.cpu,
                    ref.threads,
                    ref.depth,
                ):
                    raise ValueError(f"{name}: условия замеров BM25 расходятся с dense")
            else:
                index_cfg, alpha = systems[name]
                ref = runs.loc[index_cfg["system"]]
                weight_bytes, matrix_bytes, index_bytes = (
                    ref.weight_bytes,
                    ref.matrix_bytes,
                    ref.index_bytes,
                )
                tokenizer_bytes = (
                    downloads.at[index_cfg["model"], "downloaded_bytes"] - weight_bytes
                )
                if alpha == 1:
                    vector_p50, vector_p95 = ref.vector_p50_ms, ref.vector_p95_ms
                if alpha < 1:
                    bm_bytes = bm.loc[lex].index_bytes
                    passage_bytes = (
                        (data / "sample/passages.jsonl").stat().st_size
                        if bm.loc[lex].phrase_bonus
                        else 0
                    )
                t = timings.loc[(split, name)]
            if matrix_bytes or passage_bytes:
                id_bytes = mapping_bytes
            costs.append(
                dict(
                    split=split,
                    system=name,
                    vector_p50_ms=vector_p50,
                    vector_p95_ms=vector_p95,
                    text_p50_ms=t.p50_ms,
                    text_p95_ms=t.p95_ms,
                    weight_bytes=weight_bytes,
                    matrix_bytes=matrix_bytes,
                    ivf_bytes=index_bytes,
                    bm25_bytes=bm_bytes,
                    passage_bytes=passage_bytes,
                    tokenizer_and_config_bytes=tokenizer_bytes,
                    id_bytes=id_bytes,
                    total_bytes=weight_bytes
                    + tokenizer_bytes
                    + id_bytes
                    + matrix_bytes
                    + index_bytes
                    + bm_bytes
                    + passage_bytes,
                    cpu=row.cpu,
                    threads=row.threads,
                    peak_rss_mib=t.get("peak_rss_mib", t.get("process_peak_mib")),
                    rss_source=t.get("rss_source", "ru_maxrss"),
                    vram_mib=t.get("vram_mib", 0),
                    init_s=t.get("init_s"),
                )
            )
    return pd.DataFrame(costs)


def build_costs(results):
    rows = []
    for p in sorted((results / "diagnostics").glob("encode-*.json")):
        report = json.loads(p.read_text())
        keys = [
            "model",
            "device",
            "torch",
            "transformers",
            "batch",
            "build_s",
            "weight_bytes",
            "matrix_bytes",
            "load_s",
            "tokens",
            "docs_s",
            "tokens_s",
            "vram_mib",
            "peak_rss_mib",
            "truncated_fraction",
            "weights_prepare_s",
        ]
        row = {k: report[k] for k in keys}
        row["rss_source"] = report.get("rss_source", "ru_maxrss")
        rows.append(row)
    return pd.DataFrame(rows)
