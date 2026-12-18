from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AnswerEvaluationResult:
    faithfulness: float
    answer_relevancy: float
    citation_accuracy: float

    def __post_init__(self) -> None:
        scores = {
            "faithfulness": self.faithfulness,
            "answer_relevancy": self.answer_relevancy,
            "citation_accuracy": self.citation_accuracy,
        }

        for name, score in scores.items():
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise TypeError(f"{name} must be a number")

            if not 0.0 <= score <= 1.0:
                raise ValueError(f"{name} must be between 0.0 and 1.0")
