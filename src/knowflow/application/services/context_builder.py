from knowflow.application.dto.built_context import BuiltContext
from knowflow.application.dto.context_evidence import ContextEvidence
from knowflow.application.dto.retrieved_context import RetrievedContext
from knowflow.application.exceptions.no_evidence_fits_token_budget import (
    NoEvidenceFitsTokenBudget,
)
from knowflow.application.ports.token_counter import TokenCounter


class ContextBuilder:
    def __init__(self, token_counter: TokenCounter) -> None:
        self._token_counter = token_counter

    def build(
        self,
        contexts: tuple[RetrievedContext, ...],
        model: str,
        max_tokens: int,
    ) -> BuiltContext:
        if not model or not model.strip():
            raise ValueError("model must not be empty")

        if max_tokens < 1:
            raise ValueError("max_tokens must be greater than or equal to 1")

        if not contexts:
            raise ValueError("contexts must not be empty")

        evidence_ids = [context.evidence_id for context in contexts]
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("context evidence_ids must be unique")

        selected: list[ContextEvidence] = []
        sections: list[str] = []

        for context in contexts:
            section = f"[{context.evidence_id}]\n{context.content}"
            candidate_content = "\n\n".join([*sections, section])

            token_count = self._token_counter.count_tokens(
                candidate_content,
                model,
            )

            if token_count <= max_tokens:
                selected.append(
                    ContextEvidence(
                        evidence_id=context.evidence_id,
                        context=context,
                    )
                )
                sections.append(section)

        if not selected:
            raise NoEvidenceFitsTokenBudget("No evidence fits within the token budget")

        content = "\n\n".join(sections)
        token_count = self._token_counter.count_tokens(content, model)

        return BuiltContext(
            content=content,
            evidences=tuple(selected),
            token_count=token_count,
        )
