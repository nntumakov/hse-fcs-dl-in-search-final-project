from abc import ABC, abstractmethod
from math import log2


class Metric(ABC):
    name: str

    @property
    def mean_name(self) -> str:
        return self.name

    @abstractmethod
    def score(self, ranking: list[str], rels: dict[str, int]) -> float: ...


class CutoffMetric(Metric):
    label: str

    def __init__(self, k: int):
        if k <= 0:
            raise ValueError(k)
        self.k = k
        self.name = f"{self.label}@{k}"


class NDCG(CutoffMetric):
    label = "nDCG"

    @staticmethod
    def dcg(grades) -> float:
        return sum((2**grade - 1) / log2(i + 2) for i, grade in enumerate(grades))

    def score(self, ranking, rels) -> float:
        ideal = self.dcg(sorted(rels.values(), reverse=True)[: self.k])
        return (
            self.dcg(rels.get(d, 0) for d in ranking[: self.k]) / ideal
            if ideal
            else 0.0
        )


class AveragePrecision(Metric):
    name = "AP"
    mean_name = "MAP"

    def score(self, ranking, rels) -> float:
        total = sum(v > 0 for v in rels.values())
        hits, score = 0, 0.0
        for rank, doc in enumerate(ranking, 1):
            if rels.get(doc, 0) > 0:
                hits += 1
                score += hits / rank
        return score / total if total else 0.0


class ReciprocalRank(CutoffMetric):
    label = "RR"

    @property
    def mean_name(self) -> str:
        return f"MRR@{self.k}"

    def score(self, ranking, rels) -> float:
        for rank, doc in enumerate(ranking[: self.k], 1):
            if rels.get(doc, 0) > 0:
                return 1 / rank
        return 0.0


class Recall(CutoffMetric):
    label = "Recall"

    def score(self, ranking, rels) -> float:
        total = sum(v > 0 for v in rels.values())
        return (
            sum(rels.get(d, 0) > 0 for d in ranking[: self.k]) / total if total else 0.0
        )


class JudgedFraction(CutoffMetric):
    label = "Judged"

    def score(self, ranking, rels) -> float:
        top = ranking[: self.k]
        return sum(d in rels for d in top) / len(top) if top else 0.0
