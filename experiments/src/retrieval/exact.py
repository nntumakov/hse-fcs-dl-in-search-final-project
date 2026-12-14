import numpy as np


def top_rows(rows: np.ndarray, scores: np.ndarray, k: int):
    """При равных оценках берем меньшие номера строк. Строки матрицы идут в лексикографическом порядке docid."""
    if k <= 0 or not len(scores):
        return rows[:0], scores[:0]
    if len(scores) > k:
        cutoff = np.partition(scores, len(scores) - k)[-k]
        above = np.flatnonzero(scores > cutoff)
        ties = np.flatnonzero(scores == cutoff)
        need = k - len(above)
        if len(ties) > need:
            ties = ties[np.argpartition(rows[ties], need - 1)[:need]]
        keep = np.concatenate((above, ties))
        rows, scores = rows[keep], scores[keep]
    order = np.lexsort((rows, -scores))
    return rows[order], scores[order]


def score_rows(matrix, query, k, candidates=None, block_size=32768):
    count = len(matrix) if candidates is None else len(candidates)
    hits, values = [], []
    for start in range(0, count, block_size):
        end = min(start + block_size, count)
        if candidates is None:
            rows = np.arange(start, end, dtype=np.int32)
            vectors = matrix[start:end]
        else:
            rows = candidates[start:end]
            vectors = matrix[rows]
        scores = np.einsum("ij,j->i", vectors, query)
        rows, scores = top_rows(rows, scores, k)
        hits.append(rows)
        values.append(scores)
    if not hits:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    return top_rows(np.concatenate(hits), np.concatenate(values), k)


class ExactIndex:
    def __init__(self, matrix, block_size=32768):
        self.matrix = matrix
        self.block_size = block_size

    def search(self, query, k):
        return score_rows(self.matrix, query, k, block_size=self.block_size)
