import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info, threadpool_limits

from ..data.queries import read_split
from ..retrieval.fusion import fuse
from ..retrieval.phrase import PhraseIndex
from ..retrieval.run import DEPTH, config_from, load_index
from ..utils.memory import peak_rss_mib
from ..utils.path import data_dir
from .benchmark import benchmark


def systems(results: Path, group=None) -> dict:
    """Для каждого имени задаем источник метрик и настройки двух ветвей поиска."""
    if group:
        family = f"compress/{group}"
        saved = json.loads((results / family / "frozen.json").read_text())
        return {name: (family, cfg, saved.get("lexical"), saved.get("alpha", 1))
                for name, cfg in saved["systems"].items()}
    first = json.loads((results / "dense/frozen.json").read_text())
    small = json.loads((results / "compress/frozen.json").read_text())
    blocks = json.loads((results / "compress/ivf/frozen.json").read_text())
    lex = first["lexical"]["winner"]
    alpha = first["alpha"]
    if small["winner"] != "int8" or blocks["method"] != "blocks" or small["alpha"] != alpha:
        raise ValueError("Проверьте выбор int8, блочного IVF и вес гибрида в frozen.json")
    pca = max(small["pca"].values(), key=small["train_ndcg"].get)
    variants = {}
    for cfg in first["lexical"].values():
        variants[cfg["system"]] = ("bm25", None, cfg, 0)
    for cfg in [*first["exact"], first["ivf"]]:
        variants[cfg["system"]] = ("dense", cfg, None, 1)
    variants[first["service"]] = ("dense", first["working"], lex, alpha)
    for name in ("fp16", "int8", small["binary"], pca):
        variants[name] = ("compress", small["configs"][name], None, 1)
    variants[blocks["system"]] = ("compress/ivf", blocks, None, 1)
    name = blocks["system"].replace("e5-", "e5-int8-")
    variants[name] = ("compress/ivf", dict(blocks, int8_folder=small["working"]["folder"]), None, 1)
    variants["int8-" + first["service"]] = ("compress", small["working"], lex, alpha)
    return variants


def lexical_size(index) -> int:
    """Оцениваем размер массивов, словаря и списков строк BM25 в памяти Python."""
    size = index.offset.nbytes + index.pairs.nbytes + index.lengths.nbytes
    size += sys.getsizeof(index.vocab)
    size += sum(sys.getsizeof(k) + sys.getsizeof(v) for k, v in index.vocab.items())
    for strings in (index.ids, getattr(index, "texts", [])):
        size += sys.getsizeof(strings) + sum(map(sys.getsizeof, strings))
    return size


def vector_index(data, cfg):
    """Возвращаем индекс и размеры его массивов в памяти и на диске в байтах."""
    from ..embeddings.compression import CompressedIndex, sizes
    from ..retrieval.dense_search import open_index
    from ..retrieval.ivf_blocks import BlockIVFIndex

    if "folder" in cfg:
        info = sizes(data, cfg)
        return CompressedIndex(data, cfg), info["ram_bytes"], info["disk_bytes"]

    if cfg.get("method") == "blocks":
        index = BlockIVFIndex.load(data, cfg["model"], cfg["nlist"], cfg["nprobe"], cfg.get("int8_folder"))
    else:
        index = open_index(data, cfg)
    arrays = [index.matrix]
    ram = disk = 0
    if cfg["nlist"]:
        arrays.extend([index.centers, index.rows, index.offsets])
        ram += index.norms.nbytes
    if "int8_folder" in cfg:
        folder = Path(index.matrix.filename).parent
        disk += sum((folder / f"{key}.npy").stat().st_size for key in ("scale", "offset"))
        ram += index.scale.nbytes + index.offset.nbytes
    ram += sum(a.nbytes for a in arrays)
    disk += sum(Path(a.filename).stat().st_size for a in arrays)
    return index, ram, disk


def measure(data: Path, name: str, group=None) -> dict:
    """Один процесс на систему. Пик RSS фиксируем до сохранения выдач по готовым векторам."""
    results = data.parent / "results"
    family, cfg, lexical, alpha = systems(results, group)[name]
    topics, rels = read_split(data, results / "bm25", "dev")
    if len(topics) != 1252:
        raise ValueError(f"В dev ожидали 1252 вопроса, получили {len(topics)}")
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    cpu = next(s.split(":")[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
               if s.startswith("model name"))
    if cfg:
        import torch

        from ..embeddings.encode import Encoder, MODELS
        from ..embeddings.store import sample_ids
        from ..retrieval.dense_search import hits

        if not torch.cuda.is_available():
            raise RuntimeError("Для замера от текста нужна CUDA")
        torch.set_num_threads(1)

    start = perf_counter()
    vector_ram = lexical_ram = ids_ram = 0
    vector_disk = bm_disk = passages = mapping = model_disk = 0
    sync = None
    if lexical:
        params = config_from(lexical)
        bm, stats = load_index(data, params)
        bm_disk = stats["index_bytes"]
        if lexical["phrase_bonus"]:
            bm = PhraseIndex.from_index(bm, data, params)
            passages = (data / "sample/passages.jsonl").stat().st_size
    if cfg:
        model = cfg["model"]
        ids = sample_ids(data)
        if model == "e5-fp16":
            from ..embeddings.layers import HalfEncoder

            weights = data / "embeddings" / model / "weights"
            encoder = HalfEncoder(weights)
        else:
            weights = data / "embeddings/weights" / MODELS[model][1]
            encoder = Encoder(data, model)
        sync = encoder.sync
        index, vector_ram, vector_disk = vector_index(data, cfg)
        model_disk = sum(p.stat().st_size for p in weights.iterdir() if p.is_file())
        torch.cuda.reset_peak_memory_stats()
    init_s = perf_counter() - start
    if cfg or passages:
        mapping = (data / "sample/slice_ids.txt").stat().st_size

    def search(text, query=None):
        left = bm.search(text, DEPTH, params.k1, params.b) if lexical else []
        if not cfg:
            return left
        if query is None:
            query = encoder.encode([text], "query", batch_size=1)[0]
        right = hits(index, query, ids, DEPTH)
        return fuse(left, right, alpha, DEPTH)

    with threadpool_limits(limits=1):
        if any(pool["num_threads"] != 1 for pool in threadpool_info()):
            raise RuntimeError(f"{name}, проверьте число потоков")
        _, text = benchmark(topics, search, keep=False, sync=sync)
        rss = peak_rss_mib()
        vram = torch.cuda.max_memory_allocated() / 2**20 if cfg else 0
        vector = dict(p50_ms=None, p95_ms=None)
        if cfg:
            folder = data / "embeddings" / model
            qids = (folder / "dev_qids.txt").read_text().splitlines()
            vectors = np.load(folder / "dev.npy")
            if qids != list(topics) or vectors.shape != (len(qids), encoder.dim):
                raise ValueError(f"{folder}, проверьте dev.npy и порядок qid")
            inputs = {qid: (topics[qid], q) for qid, q in zip(qids, vectors)}
            extra = "candidates" in cfg or "pca_dim" in cfg
            run, vector = benchmark(inputs, lambda x: search(*x), keep=extra)
            if extra:
                from ..embeddings.compression import sizes
                from .dense import save_run

                if run.keys() != rels.keys() or any(len(row) != DEPTH for row in run.values()):
                    raise ValueError(f"{name}, неполная выдача на dev")
                info = dict(cfg, **sizes(data, cfg))
                save_run(results / "compress", "dev", name, run, rels, "025", "fp32", "compression", info)

    if lexical:
        lexical_ram = lexical_size(bm)
    if cfg:
        ids_ram = sys.getsizeof(ids) + sum(map(sys.getsizeof, ids))
    source = name.removeprefix("int8-") if alpha < 1 else name
    return dict(
        system=name, iteration=1 if family in ("bm25", "dense") else 2, split="dev",
        source=f"{family}/dev/{source}/per_query.csv", n_queries=len(topics), depth=DEPTH,
        threads=1, warmup=10, passes=3, text_p50_ms=text["p50_ms"], text_p95_ms=text["p95_ms"],
        vector_p50_ms=vector["p50_ms"], vector_p95_ms=vector["p95_ms"], peak_rss_mib=rss,
        rss_source="VmHWM", vram_mib=vram, index_mib=(vector_ram + lexical_ram + ids_ram) / 2**20,
        vector_ram_bytes=vector_ram, bm25_ram_bytes=lexical_ram, ids_ram_bytes=ids_ram,
        vector_disk_bytes=vector_disk, bm25_bytes=bm_disk, passage_bytes=passages, id_bytes=mapping,
        model_bytes=model_disk, total_bytes=vector_disk + bm_disk + passages + mapping + model_disk,
        init_s=init_s, cpu=cpu, gpu=torch.cuda.get_device_name() if cfg else "", started=started,
    )


def measure_all(data: Path, group=None):
    results = data.parent / "results"
    out = results / "compress" / (group or "summary")
    rows = []
    for name in systems(results, group):
        print(datetime.now().isoformat(timespec="seconds"), name, flush=True)
        args = [sys.executable, "-m", "src.evaluation.final_cost", name]
        if group:
            args.append(group)
        row = json.loads(subprocess.check_output(args, cwd=data.parent / "experiments", text=True))
        rows.append(row)
        print(f"p95 = {row['text_p95_ms']:.2f} мс" if group else json.dumps(row), flush=True)
    cost = pd.DataFrame(rows)
    cost.to_csv(out / "final_cost.csv", index=False)
    if group:
        return cost
    # У IVF и гибрида на двух машинах различаются метрики отдельных вопросов.
    columns = ["system", "qid", "returned", "nDCG@10", "Recall@100", "Judged@10"]
    tables = [pd.read_csv(results / path, usecols=columns, dtype={"qid": str}, float_precision="round_trip")
              for path in cost.loc[cost.iteration == 1, "source"]]
    pd.concat(tables).to_csv(out / "it1_per_query.csv", index=False)


def cost_table(data, out, base):
    cost = measure_all(data, out.name)
    ref = pd.read_csv(out.parent / "summary/final_cost.csv")
    table = pd.concat([ref[ref.system == base], cost]).set_index("system")
    table["disk_gib"] = table.total_bytes / 2**30
    return table[["text_p95_ms", "vector_p95_ms", "peak_rss_mib", "disk_gib"]]


if __name__ == "__main__":
    if len(sys.argv) == 1:
        measure_all(data_dir())
    else:
        print(json.dumps(measure(data_dir(), *sys.argv[1:])))
