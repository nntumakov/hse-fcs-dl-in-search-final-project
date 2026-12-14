import json
import platform
import sys
from itertools import islice
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
import transformers

from ..utils.memory import peak_rss_mib
from ..data.queries import SEED, read_split
from ..retrieval.bm25 import documents
from .encode import Encoder, MODELS, passage


ENCODING_VERSION = 1


def sample_ids(data: Path):
    ids = (data / "sample/slice_ids.txt").read_text().splitlines()
    if len(ids) != 500_000 or any(a >= b for a, b in zip(ids, ids[1:])):
        raise ValueError(
            "Ожидали 500000 уникальных упорядоченных docid в slice_ids.txt"
        )
    return ids


def encode_topics(encoder, topics, role="query", batch_size=32):
    return encoder.encode(list(topics.values()), role, batch_size, labels=list(topics))


def write_queries(
    folder: Path, split: str, encoder: Encoder, topics: dict, batch: int
) -> np.ndarray:
    """Сохраняем векторы в порядке topics и рядом записываем qid."""
    vectors = encode_topics(encoder, topics, batch_size=batch)
    if vectors.shape != (len(topics), encoder.dim):
        raise ValueError(f"{encoder.name}: неверная форма матрицы запросов {split}")
    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1, rtol=0, atol=1e-4):
        raise ValueError(f"{encoder.name}: неверная норма вектора запроса {split}")
    with TemporaryDirectory(dir=folder) as tmp:
        temp = Path(tmp)
        np.save(temp / f"{split}.npy", vectors)
        (temp / f"{split}_qids.txt").write_text("\n".join(topics) + "\n")
        for path in temp.iterdir():
            path.replace(folder / path.name)
    return vectors


def train_queries(data, name):
    folder = data / "embeddings" / name
    return (folder / "train_qids.txt").read_text().splitlines(), np.load(
        folder / "train.npy"
    )


def matrix(data, name):
    return np.load(data / "embeddings" / name / "docs.npy", mmap_mode="r")


def pilot_batches(encoder, pilot, full_lengths):
    timings = []
    sizes = [16, 32, 64]
    longest = pilot[np.argmax(full_lengths)]
    while sizes:
        batch = sizes.pop(0)
        try:
            encoder.encode([longest] * batch, "passage", batch)
            if encoder.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            _, lens, _ = encoder.batches(pilot, "passage", batch)
            elapsed = perf_counter() - start
            timings.append(
                dict(
                    batch=batch,
                    docs_s=len(pilot) / elapsed,
                    tokens_s=float(lens.sum() / elapsed),
                    vram_mib=torch.cuda.max_memory_allocated() / 2**20
                    if encoder.device == "cuda"
                    else 0,
                )
            )
        except torch.OutOfMemoryError:
            if batch == 1:
                raise
            sizes = [] if timings else [batch // 2]
            torch.cuda.empty_cache()
    return timings


def build(data: Path, name: str):
    sample = data / "sample"
    ids = sample_ids(data)
    topics, _ = read_split(data, data.parent / "results/bm25", "train")
    folder = data / "embeddings" / name
    folder.mkdir(parents=True, exist_ok=True)
    diag = data.parent / "results/dense/diagnostics"
    diag.mkdir(parents=True, exist_ok=True)
    model_id, revision, limit, dim = MODELS[name]
    recipe = dict(
        model=name,
        model_id=model_id,
        revision=revision,
        seed=SEED,
        corpus="MIRACL-RU v1.0 / sample seed 20260605",
        fields="title + newline + text",
        pooling="masked mean + L2",
        role_prefix=name == "e5",
        max_length=limit,
        dtype="float32",
        shape=[len(ids), dim],
    )
    inputs = {}
    for path in (sample / "passages.jsonl", sample / "slice_ids.txt"):
        stat = path.stat()
        inputs[path.name] = [stat.st_size, stat.st_mtime_ns]
    inputs["topics"] = [[qid, text] for qid, text in topics.items()]
    meta = folder / "meta.json"
    diagnostics = diag / f"encode-{name}.json"
    take = sorted(Random(SEED).sample(range(len(ids)), 2048))
    (diag / "pilot_ids.txt").write_text("\n".join(ids[i] for i in take) + "\n")
    files = ("docs.npy", "train.npy", "train_qids.txt")
    if meta.exists() and all((folder / f).exists() for f in files):
        saved = json.loads(meta.read_text())
        same_inputs = all(saved["inputs"].get(k) == v for k, v in inputs.items())
        same_recipe = all(saved.get(k) == v for k, v in recipe.items())
        # Версию меняем при изменении вычислений, влияющем на значения матрицы.
        if (
            same_inputs
            and same_recipe
            and saved.get("encoding_version", 1) == ENCODING_VERSION
        ):
            if not diagnostics.exists():
                diagnostics.write_text(
                    json.dumps(
                        {k: v for k, v in saved.items() if k != "inputs"}, indent=2
                    )
                )
            return saved
    encoder = Encoder(data, name)
    wanted = set(take)
    pilot = [passage(d) for i, d in enumerate(documents(sample)) if i in wanted]
    texts = [
        "Кто открыл Анта́рктиду?",
        "1941",
        passage({"title": "", "text": "Короткий абзац"}),
        max(pilot, key=len),
    ]
    together, _, norms = encoder.batches(texts, "passage", 4)
    singles = np.vstack([encoder.encode([t], "passage", 1) for t in texts])
    pad_error = float(np.abs(together[-1] - singles).max())
    if pad_error > 0.0001:
        raise ValueError(f"{name}: отличие при padding {pad_error}")
    full_lengths = [
        len(t)
        for t in encoder.tokenizer(encoder.inputs(pilot, "passage"), verbose=False)[
            "input_ids"
        ]
    ]
    timings = pilot_batches(encoder, pilot, full_lengths)
    batch = max(timings, key=lambda x: x["docs_s"])["batch"]
    if encoder.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with TemporaryDirectory(dir=folder) as tmp:
        temp = Path(tmp)
        array = np.lib.format.open_memmap(
            temp / "docs.npy", mode="w+", dtype="float32", shape=(len(ids), encoder.dim)
        )
        start = perf_counter()
        token_count = offset = 0
        stream = documents(sample)
        examples = {}
        while block := list(islice(stream, 1024)):
            texts = [passage(d) for d in block]
            labels = [d["docid"] for d in block]
            while True:
                try:
                    vectors, lengths, _ = encoder.batches(
                        texts, "passage", batch, labels=labels
                    )
                    break
                except torch.OutOfMemoryError:
                    if batch == 1:
                        raise
                batch //= 2
                torch.cuda.empty_cache()
            array[offset : offset + len(block)] = vectors[-1]
            for i in (0, len(ids) // 2, len(ids) - 1):
                if offset <= i < offset + len(block):
                    examples[i] = passage(block[i - offset])
            token_count += int(lengths.sum())
            offset += len(block)
            if offset % 16384 == 0:
                print(f"{name}: {offset}/{len(ids)}", flush=True)
        array.flush()
        elapsed = perf_counter() - start
        max_error = 0.0
        for i in range(0, offset, 8192):
            errors = np.abs(np.linalg.norm(array[i : i + 8192], axis=1) - 1)
            bad = ~np.isfinite(errors) | (errors > 1e-4)
            if bad.any():
                row = i + np.flatnonzero(bad)[0]
                raise ValueError(f"{name}: ошибочная норма вектора {ids[row]}")
            max_error = max(max_error, float(errors.max()))
        if offset != len(ids):
            raise ValueError(f"{name}: записано {offset} из {len(ids)} строк")
        for i, t in examples.items():
            if np.max(np.abs(array[i] - encoder.encode([t], "passage", 1)[0])) > 1e-4:
                raise ValueError(f"Вектор не совпал для {ids[i]}")
        del array
        write_queries(temp, "train", encoder, topics, batch)
        report = dict(
            **recipe,
            inputs=inputs,
            encoding_version=ENCODING_VERSION,
            pilot=timings,
            padding_error=pad_error,
            pre_norm=norms.tolist(),
            post_norm_max_error=max_error,
            truncated_fraction=float(np.mean(np.array(full_lengths) > encoder.limit)),
            batch=batch,
            build_s=elapsed,
            docs_s=offset / elapsed,
            tokens=token_count,
            tokens_s=token_count / elapsed,
            matrix_bytes=(temp / "docs.npy").stat().st_size,
            weight_bytes=encoder.weight_bytes,
            weights_prepare_s=encoder.download_s,
            load_s=encoder.load_s,
            peak_rss_mib=peak_rss_mib(),
            rss_source="VmHWM",
            vram_mib=torch.cuda.max_memory_allocated() / 2**20
            if encoder.device == "cuda"
            else 0,
            device=torch.cuda.get_device_name()
            if encoder.device == "cuda"
            else platform.machine(),
            torch=torch.__version__,
            transformers=transformers.__version__,
        )
        meta.unlink(missing_ok=True)
        for path in temp.iterdir():
            path.replace(folder / path.name)
        (temp / "meta.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2)
        )
        (temp / "meta.json").replace(meta)
    diagnostics.write_text(
        json.dumps(
            {k: v for k, v in report.items() if k != "inputs"},
            ensure_ascii=False,
            indent=2,
        )
    )
    return report


if __name__ == "__main__":
    build(Path(sys.argv[1]), sys.argv[2])
