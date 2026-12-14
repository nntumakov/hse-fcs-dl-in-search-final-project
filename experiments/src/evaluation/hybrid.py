import json
from time import perf_counter

from ..retrieval.fusion import fuse
from .dense import save_run


def hybrid_name(alpha, lexical, dense):
    if alpha == 0:
        return lexical
    if alpha == 1:
        return dense
    return f"fusion-{alpha:.2f}"


def measure_fusion(results, split, left, right, rels, lexical, settings, alpha, stage):
    if left.keys() - rels.keys() or right.keys() != rels.keys():
        raise ValueError(f"Разные qid у источников слияния на {split}")
    start = perf_counter()
    run = {q: fuse(left.get(q, []), right[q], alpha) for q in rels}
    cfg = dict(
        settings,
        alpha=alpha,
        lexical=lexical,
        dense=settings["system"],
        fusion_s=perf_counter() - start,
        missing="min(z) - 1",
        empty=0,
        ddof=0,
    )
    source = json.loads((results / split / settings["system"] / "run.json").read_text())
    for key in (
        "device",
        "revision",
        "model_id",
        "fields",
        "dtype",
        "pooling",
        "role_prefix",
        "max_length",
    ):
        cfg[key] = source[key]
    name = hybrid_name(alpha, lexical, settings["system"])
    return save_run(
        results, split, name, run, rels, stage, settings["system"], "fusion weight", cfg
    )
