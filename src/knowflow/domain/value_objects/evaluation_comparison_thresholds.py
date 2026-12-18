from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class EvaluationComparisonThresholds:
    recall: float = 0.02
    precision: float = 0.02
    mrr: float = 0.02
    ndcg: float = 0.02
    faithfulness: float = 0.05
    answer_relevancy: float = 0.05
    citation_accuracy: float = 0.02

    def __post_init__(self) -> None:
        for name, value in (
            ("recall", self.recall),
            ("precision", self.precision),
            ("mrr", self.mrr),
            ("ndcg", self.ndcg),
            ("faithfulness", self.faithfulness),
            ("answer_relevancy", self.answer_relevancy),
            ("citation_accuracy", self.citation_accuracy),
        ):
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not isfinite(value)
                or value < 0
            ):
                raise ValueError(
                    f"{name} threshold must be a non-negative finite number"
                )
