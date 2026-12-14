import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits

from ..utils.memory import peak_rss_mib
from ..data.queries import SEED
from ..embeddings.store import matrix
from .exact import score_rows


class IVFIndex:
    def __init__(self, vectors, centers, offsets, rows, nprobe):
        self.matrix = vectors
        self.centers = centers
        self.norms = np.einsum("ij,ij->i", centers, centers)
        self.offsets = offsets
        self.rows = rows
        self.nprobe = nprobe

    @classmethod
    def load(cls, data, model, nlist, nprobe):
        folder = data / "indexes/dense" / model / str(nlist)
        arrays = [
            np.load(folder / f"{n}.npy", mmap_mode="r")
            for n in ("centers", "offsets", "rows")
        ]
        return cls(matrix(data, model), *arrays, nprobe)

    def cells(self, query):
        distances = self.norms - 2 * (self.centers @ query)
        return distances.argsort(kind="stable")[: self.nprobe]

    def search(self, query, k):
        cells = self.cells(query)
        rows = np.concatenate(
            [self.rows[self.offsets[i] : self.offsets[i + 1]] for i in cells]
        )
        return score_rows(self.matrix, query, k, rows)


def build(data: Path, model: str, nlist: int):
    vectors = matrix(data, model)
    results = data.parent / "results/dense/diagnostics"
    results.mkdir(parents=True, exist_ok=True)
    folder = data / "indexes/dense" / model / str(nlist)
    inputs = {
        p.name: [p.stat().st_size, p.stat().st_mtime_ns]
        for p in (Path(vectors.filename), Path(__file__), data / "sample/slice_ids.txt")
    }
    meta = folder / "index.json"
    if meta.exists() and all(
        (folder / f"{n}.npy").exists() for n in ("centers", "offsets", "rows")
    ):
        saved = json.loads(meta.read_text())
        if saved.get("inputs") == inputs and (results / "centroid_rows.txt").exists():
            return saved
    rng = np.random.default_rng(SEED)
    sample = np.sort(rng.choice(len(vectors), 32768, replace=False))
    np.savetxt(results / "centroid_rows.txt", sample, fmt="%d")
    start = perf_counter()
    estimator = MiniBatchKMeans(
        n_clusters=nlist, batch_size=2048, n_init=1, max_iter=30, random_state=SEED
    )
    with threadpool_limits(limits=4):
        centers = estimator.fit(vectors[sample]).cluster_centers_
        fit_s = perf_counter() - start
        start = perf_counter()
        norms = np.einsum("ij,ij->i", centers, centers)
        labels = np.empty(len(vectors), np.int32)
        for i in range(0, len(vectors), 4096):
            block = vectors[i : i + 4096]
            labels[i : i + len(block)] = (norms - 2 * (block @ centers.T)).argmin(
                axis=1
            )
    sizes = np.bincount(labels, minlength=nlist)
    offsets = np.r_[0, sizes.cumsum()]
    rows = labels.argsort(kind="stable").astype(np.int32)
    if not np.array_equal(np.sort(rows), np.arange(len(vectors))) or offsets[-1] != len(
        vectors
    ):
        raise ValueError(f"Не все строки назначены ячейкам IVF {nlist}")
    assign_s = perf_counter() - start
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as tmp:
        temp = Path(tmp)
        for name, array in [("centers", centers), ("offsets", offsets), ("rows", rows)]:
            np.save(temp / f"{name}.npy", array)
        info = dict(
            model=model,
            nlist=nlist,
            seed=SEED,
            batch_size=2048,
            max_iter=30,
            n_init=1,
            fit_rows=len(sample),
            fit_s=fit_s,
            assign_s=assign_s,
            index_bytes=sum(p.stat().st_size for p in temp.iterdir()),
            matrix_bytes=vectors.filename.stat().st_size
            if isinstance(vectors.filename, Path)
            else Path(vectors.filename).stat().st_size,
            peak_rss_mib=peak_rss_mib(),
            rss_source="VmHWM",
            size_min=int(sizes.min()),
            size_p50=float(np.median(sizes)),
            size_p95=float(np.percentile(sizes, 95)),
            size_max=int(sizes.max()),
        )
        info.update(
            inputs=inputs,
            matrix=f"embeddings/{model}/docs.npy",
            ids="sample/slice_ids.txt",
        )
        meta.unlink(missing_ok=True)
        for p in temp.iterdir():
            p.replace(folder / p.name)
        (temp / "index.json").write_text(json.dumps(info, indent=2))
        (temp / "index.json").replace(meta)
    return info


if __name__ == "__main__":
    build(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
