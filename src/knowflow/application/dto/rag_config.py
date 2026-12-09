from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RAGConfig:
    model: str
    model_context_window: int
    max_context_tokens: int
    max_output_tokens: int
    temperature: float
    retrieval_limit: int = 10

    def __post_init__(self) -> None:
        if not self.model or not self.model.strip():
            raise ValueError("model must not be empty")

        if self.model_context_window < 1:
            raise ValueError("model_context_window must be greater than or equal to 1")

        if self.max_context_tokens < 1:
            raise ValueError("max_context_tokens must be greater than or equal to 1")

        if self.max_output_tokens < 1:
            raise ValueError("max_output_tokens must be greater than or equal to 1")

        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature must be between 0.0 and 2.0")

        if self.retrieval_limit < 1:
            raise ValueError("retrieval_limit must be greater than or equal to 1")
