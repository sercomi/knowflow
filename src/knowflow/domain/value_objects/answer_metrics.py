from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class AnswerMetrics:
    faithfulness: float
    answer_relevancy: float
    citation_accuracy: float

    def __post_init__(self) -> None:
        for name, value in (
            ("faithfulness", self.faithfulness),
            ("answer_relevancy", self.answer_relevancy),
            ("citation_accuracy", self.citation_accuracy),
        ):
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"{name} must be a number")

            if not isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
