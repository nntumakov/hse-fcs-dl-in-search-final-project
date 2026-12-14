from pathlib import Path
from shutil import copyfile
from time import perf_counter

import numpy as np

from ..embeddings.store import matrix
from .exact import top_rows
from .ivf import IVFIndex


def block_dir(data, model, nlist, int8_folder):
    name = model if int8_folder is None else f"{model}-int8"
    return data / "indexes/compress/ivf" / name / str(nlist)


def copy_lists(data, model, nlist, int8_folder):
    folder = block_dir(data, model, nlist, int8_folder)
    folder.mkdir(parents=True, exist_ok=True)
    source = data / "indexes/dense" / model / str(nlist)
    for name in ("centers.npy", "offsets.npy", "rows.npy"):
        copyfile(source / name, folder / name)
    if int8_folder is not None:
        for name in ("scale.npy", "offset.npy"):
            copyfile(data / "embeddings" / int8_folder / name, folder / name)
    return folder


def build_blocks(data: Path, model: str, nlist: int, int8_folder=None):
    """Записываем строки матрицы в порядке готовых списков IVF исходной модели."""
    folder = copy_lists(data, model, nlist, int8_folder)
    rows = np.load(folder / "rows.npy")
    vectors = matrix(data, int8_folder or model)
    start = perf_counter()
    path = folder / "docs.npy"
    blocks = np.lib.format.open_memmap(path, "w+", dtype=vectors.dtype, shape=vectors.shape)
    for left in range(0, len(rows), 32768):
        right = left + 32768
        blocks[left:right] = vectors[rows[left:right]]
    blocks.flush()
    return dict(matrix_bytes=path.stat().st_size, reorder_s=perf_counter() - start)


class BlockIVFIndex(IVFIndex):
    """matrix хранит векторы в порядке списков, rows хранит исходные номера строк."""

    @classmethod
    def load(cls, data, model, nlist, nprobe, int8_folder=None):
        folder = block_dir(data, model, nlist, int8_folder)
        names = ("docs", "centers", "offsets", "rows")
        arrays = [np.load(folder / f"{name}.npy", mmap_mode="r") for name in names]
        index = cls(*arrays, nprobe)
        if int8_folder is not None:
            index.scale = np.load(folder / "scale.npy")
            index.offset = np.load(folder / "offset.npy")
        return index

    def search(self, query, k):
        cells = self.cells(query)
        if self.matrix.dtype == np.int8:
            # До выбора списков нужен исходный запрос. Для оценок переносим масштаб к запросу.
            shift = self.offset @ query
            query = self.scale * query
        rows, scores = [], []
        for i in cells:
            left, right = self.offsets[i], self.offsets[i + 1]
            rows.append(self.rows[left:right])
            scores.append(np.einsum("ij,j->i", self.matrix[left:right], query))
        if not rows:
            return self.rows[:0], np.empty(0, dtype=query.dtype)
        values = np.concatenate(scores)
        if self.matrix.dtype == np.int8:
            values += shift
        return top_rows(np.concatenate(rows), values, k)
