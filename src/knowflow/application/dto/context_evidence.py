from dataclasses import dataclass

from knowflow.application.dto.retrieved_context import RetrievedContext


@dataclass(frozen=True, slots=True)
class ContextEvidence:
    evidence_id: str
    context: RetrievedContext

    def __post_init__(self) -> None:
        if not self.evidence_id or not self.evidence_id.strip():
            raise ValueError("evidence_id must not be empty")

        if not isinstance(self.context, RetrievedContext):
            raise TypeError("context must be a RetrievedContext")

        if self.evidence_id != self.context.evidence_id:
            raise ValueError("evidence_id must match context.evidence_id")
