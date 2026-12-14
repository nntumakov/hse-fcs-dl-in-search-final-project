import numpy as np


def normalize(ranking):
    if not ranking:
        return {}, 0.0
    values = np.asarray([s for _, s in ranking], dtype=np.float64)
    deviation = values.std()
    scores = (
        (values - values.mean()) / deviation
        if deviation >= 1e-8
        else np.zeros(len(values))
    )
    return dict(zip((doc for doc, _ in ranking), scores.tolist())), float(
        scores.min() - 1
    )


def fuse(bm25, dense, alpha, k=1000):
    if not 0 <= alpha <= 1:
        raise ValueError(f"Некорректный вес {alpha}")
    if alpha == 0:
        return bm25[:k]
    if alpha == 1:
        return dense[:k]
    left, missing_left = normalize(bm25)
    right, missing_right = normalize(dense)
    scores = [
        (
            doc,
            (1 - alpha) * left.get(doc, missing_left)
            + alpha * right.get(doc, missing_right),
        )
        for doc in left.keys() | right.keys()
    ]
    return sorted(scores, key=lambda x: (-x[1], x[0]))[:k]
