from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class RetrievalMetrics:
    recall: float
    precision: float
    mrr: float
    ndcg: float

    def __post_init__(self) -> None:
        for name, value in (
            ("recall", self.recall),
            ("precision", self.precision),
            ("mrr", self.mrr),
            ("ndcg", self.ndcg),
        ):
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"{name} must be a number")

            if not isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
