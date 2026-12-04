from dataclasses import dataclass

from knowflow.application.dto.citation import Citation


@dataclass(frozen=True, slots=True)
class RAGResponse:
    answer: str
    citations: tuple[Citation, ...]
    input_tokens: int
    output_tokens: int
    latency_ms: int
    abstained: bool = False

    def __post_init__(self) -> None:
        if not self.answer or not self.answer.strip():
            raise ValueError("answer must not be empty")
        if self.input_tokens < 0:
            raise ValueError("input_tokens must be greater than or equal to 0")
        if self.output_tokens < 0:
            raise ValueError("output_tokens must be greater than or equal to 0")
        if self.latency_ms < 0:
            raise ValueError("latency_ms must be greater than or equal to 0")
        if any(not isinstance(citation, Citation) for citation in self.citations):
            raise TypeError("citations must contain Citation instances")
        if not isinstance(self.abstained, bool):
            raise TypeError("abstained must be a boolean")
