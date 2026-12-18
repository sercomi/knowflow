from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AnswerJudgeResult:
    faithfulness: float
    answer_relevancy: float
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    citation_accuracy: float | None = None

    def __post_init__(self) -> None:
        scores = {
            "faithfulness": self.faithfulness,
            "answer_relevancy": self.answer_relevancy,
            "citation_accuracy": self.citation_accuracy,
        }

        for name, score in scores.items():
            if score is None and name == "citation_accuracy":
                continue

            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise TypeError(f"{name} must be a number")

            if not 0.0 <= score <= 1.0:
                raise ValueError(f"{name} must be between 0.0 and 1.0")

            if not self.provider or not self.provider.strip():
                raise ValueError("provider must not be empty")

            if not self.model or not self.model.strip():
                raise ValueError("model must not be empty")

            for name, value in {
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "latency_ms": self.latency_ms,
            }.items():
                if isinstance(value, bool) or not isinstance(value, int):
                    raise TypeError(f"{name} must be an integer")

                if value < 0:
                    raise ValueError(f"{name} must be greater than or equal to 0")
