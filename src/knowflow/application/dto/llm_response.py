from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LLMResponse:
    content: str
    evidence_ids: tuple[str, ...]
    abstained: bool
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    provider: str

    def __post_init__(self) -> None:
        if not self.content or not self.content.strip():
            raise ValueError("content must not be empty")

        if not self.model or not self.model.strip():
            raise ValueError("model must not be empty")

        if any(not evidence_id.strip() for evidence_id in self.evidence_ids):
            raise ValueError("evidence_ids must not contain empty values")

        if not isinstance(self.abstained, bool):
            raise TypeError("abstained must be a boolean")

        if len(set(self.evidence_ids)) != len(self.evidence_ids):
            raise ValueError("evidence_ids must not contain duplicates")

        if self.input_tokens < 0:
            raise ValueError("input_tokens must be greater than or equal to 0")

        if self.output_tokens < 0:
            raise ValueError("output_tokens must be greater than or equal to 0")

        if self.latency_ms < 0:
            raise ValueError("latency_ms must be greater than or equal to 0")

        if not self.provider or not self.provider.strip():
            raise ValueError("provider must not be empty")
