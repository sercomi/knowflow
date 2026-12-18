import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalEvaluationSummary:
    query_count: int
    k: int
    mean_recall: float
    mean_precision: float
    mean_mrr: float
    mean_ndcg: float

    def __post_init__(self) -> None:
        if (
            isinstance(self.query_count, bool)
            or not isinstance(self.query_count, int)
            or self.query_count <= 0
        ):
            raise ValueError("query_count must be a positive integer")

        if isinstance(self.k, bool) or not isinstance(self.k, int) or self.k <= 0:
            raise ValueError("k must be a positive integer")

        for metric_name in (
            "mean_recall",
            "mean_precision",
            "mean_mrr",
            "mean_ndcg",
        ):
            value = getattr(self, metric_name)

            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{metric_name} must be a number")

            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{metric_name} must be between 0.0 and 1.0")
