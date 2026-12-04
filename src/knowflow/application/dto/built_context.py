from dataclasses import dataclass

from knowflow.application.dto.context_evidence import ContextEvidence


@dataclass(frozen=True, slots=True)
class BuiltContext:
    content: str
    evidences: tuple[ContextEvidence, ...]
    token_count: int

    def __post_init__(self) -> None:
        if not self.content or not self.content.strip():
            raise ValueError("content must not be empty")

        if any(
            not isinstance(evidence, ContextEvidence) for evidence in self.evidences
        ):
            raise TypeError("evidences must contain ContextEvidence instances")

        if self.token_count < 0:
            raise ValueError("token_count must be greater than or equal to 0")

        evidence_ids = [evidence.evidence_id for evidence in self.evidences]
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("evidence_ids must be unique")
