import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalEvaluationResult:
    query_id: str
    k: int
    recall: float
    precision: float
    mrr: float
    ndcg: float

    def __post_init__(self) -> None:
        if not self.query_id.strip():
            raise ValueError("query_id cannot be empty")

        if isinstance(self.k, bool) or not isinstance(self.k, int) or self.k <= 0:
            raise ValueError("k must be a positive integer")

        for metric_name in ("recall", "precision", "mrr", "ndcg"):
            value = getattr(self, metric_name)

            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{metric_name} must be a number")

            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{metric_name} must be between 0.0 and 1.0")
