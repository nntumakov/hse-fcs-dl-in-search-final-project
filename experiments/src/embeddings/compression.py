from pathlib import Path

import numpy as np
import torch

from ..retrieval.exact import ExactIndex, top_rows


def calibration_rows(n: int, size: int, seed: int) -> np.ndarray:
    return np.sort(np.random.default_rng(seed).choice(n, size, replace=False))


def project(x, mean, components, normalize):
    """Для запросов и абзацев используем одно среднее и одни и те же оси PCA, рассчитанные по абзацам."""
    vectors = (x - mean) @ components.T
    if normalize:
        norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
        vectors /= np.where(norms > 0, norms, 1)
    return vectors


def quantizer(sample: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Код -128 соответствует минимуму координаты, 127 - максимуму."""
    lo, hi = sample.min(axis=0), sample.max(axis=0)
    scale = (hi - lo) / 255
    scale[scale == 0] = 1
    return lo + 128 * scale, scale


def build_matrix(folder: Path, docs, dtype: str, sample_rows=None, pca=None, normalize=False):
    """Пишем строки в порядке slice_ids. Для int8 границы берем после проекции."""
    folder.mkdir(parents=True, exist_ok=True)
    dim = docs.shape[1] if pca is None else len(pca[1])
    if pca is not None:
        np.save(folder / "mean.npy", pca[0])
        np.save(folder / "components.npy", pca[1])
    if dtype == "int8":
        sample = docs[sample_rows]
        if pca is not None:
            sample = project(sample, *pca, normalize)
        offset, scale = quantizer(sample)
        np.save(folder / "offset.npy", offset)
        np.save(folder / "scale.npy", scale)

    out = np.lib.format.open_memmap(folder / "docs.npy", mode="w+", dtype=dtype, shape=(len(docs), dim))
    for start in range(0, len(docs), 8192):
        block = docs[start : start + 8192]
        if pca is not None:
            block = project(block, *pca, normalize)
        if dtype == "int8":
            block = np.rint((block - offset) / scale).clip(-128, 127)
        out[start : start + len(block)] = block
    out.flush()


def pack_signs(path: Path, docs: np.ndarray) -> None:
    signs = np.lib.format.open_memmap(path, mode="w+", dtype="uint8", shape=(len(docs), docs.shape[1] // 8))
    for start in range(0, len(docs), 8192):
        block = docs[start : start + 8192]
        signs[start : start + len(block)] = np.packbits(block >= 0, axis=1)
    signs.flush()


def matrix_files(data: Path, cfg: dict) -> dict[str, Path]:
    root = data / "embeddings"
    folder = root / cfg["folder"]
    files = {"docs": folder / "docs.npy"}
    if cfg.get("pca_dim"):
        files.update(mean=folder / "mean.npy", components=folder / "components.npy")
    if cfg["dtype"] == "int8":
        files.update(offset=folder / "offset.npy", scale=folder / "scale.npy")
    if cfg.get("candidates"):
        files["signs"] = root / "compress/signs.npy"
    return files


def sizes(data: Path, cfg: dict) -> dict:
    paths = matrix_files(data, cfg)
    storage = {k: p.stat().st_size for k, p in paths.items()}
    memory = {k: np.load(p, mmap_mode="r").nbytes for k, p in paths.items()}
    return dict(
        matrix_bytes=memory["docs"] + memory.get("signs", 0),
        matrix_disk_bytes=storage["docs"] + storage.get("signs", 0),
        ram_bytes=sum(memory.values()),
        disk_bytes=sum(storage.values()),
        arrays_bytes=memory,
    )


class CompressedIndex:
    """На входе исходный вектор запроса E5 в fp32. Возвращаем строки и оценки."""

    def __init__(self, data: Path, cfg: dict):
        self.cfg = cfg
        paths = matrix_files(data, cfg)
        # Режим c дает PyTorch доступ к буферу без изменения файла.
        self.docs = np.load(paths["docs"], mmap_mode="c")
        if self.docs.dtype != cfg["dtype"] or list(self.docs.shape) != cfg["shape"]:
            raise ValueError(f"{paths['docs']}: ожидали {cfg['shape']} {cfg['dtype']}")
        if "components" in paths:
            self.mean = np.load(paths["mean"])
            self.components = np.load(paths["components"])
        if "scale" in paths:
            self.offset = np.load(paths["offset"])
            self.scale = np.load(paths["scale"])
        if "signs" in paths:
            self.signs = np.load(paths["signs"], mmap_mode="r").view(np.uint64)
        if self.docs.dtype == np.float32:
            self.exact = ExactIndex(self.docs)

    def binary_candidates(self, query):
        bits = np.packbits(query >= 0).view(np.uint64)
        distance = np.bitwise_count(self.signs ^ bits).sum(axis=1, dtype=np.int16)
        rows = np.arange(len(self.docs), dtype=np.int32)
        return top_rows(rows, -distance, self.cfg["candidates"])[0]

    def search(self, query, k):
        if self.cfg.get("pca_dim"):
            query = project(query, self.mean, self.components, self.cfg["normalize"])
        if self.docs.dtype == np.float32:
            return self.exact.search(query, k)

        shift = 0
        if self.docs.dtype == np.int8:
            # (offset + scale * code) @ q = offset @ q + code @ (scale * q).
            shift = self.offset @ query
            scaled = self.scale * query
        else:
            scaled = query
        if self.cfg.get("candidates"):
            rows = self.binary_candidates(query)
            vectors = self.docs[rows].astype(np.float32)
            scores = np.einsum("ij,j->i", vectors, scaled) + shift
        else:
            rows = np.arange(len(self.docs), dtype=np.int32)
            scores = np.empty(len(rows), dtype=np.float32)
            block = self.cfg["block_size"]
            for start in range(0, len(rows), block):
                vectors = torch.from_numpy(self.docs[start : start + block]).float().numpy()
                scores[start : start + block] = np.einsum("ij,j->i", vectors, scaled)
            scores += shift
        return top_rows(rows, scores, k)
