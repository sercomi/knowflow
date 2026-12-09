from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RAGTokenBudget:
    max_context_tokens: int
    max_output_tokens: int
    safety_margin_tokens: int = 256

    def __post_init__(self) -> None:
        if self.max_context_tokens < 1:
            raise ValueError("max_context_tokens must be greater than or equal to 1")

        if self.max_output_tokens < 1:
            raise ValueError("max_output_tokens must be greater than or equal to 1")

        if self.safety_margin_tokens < 0:
            raise ValueError("safety_margin_tokens must be greater than or equal to 0")
