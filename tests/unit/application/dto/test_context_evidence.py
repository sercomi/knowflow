from uuid import uuid4

import pytest

from knowflow.application.dto.context_evidence import ContextEvidence
from knowflow.application.dto.retrieved_context import RetrievedContext


@pytest.fixture
def retrieved_context() -> RetrievedContext:
    return RetrievedContext(
        evidence_id="E1",
        document_id=uuid4(),
        document_version_id=uuid4(),
        chunk_id=uuid4(),
        chunk_index=0,
        content="This is a document chunk.",
        page_numbers=(1, 2),
        start_char=0,
        end_char=100,
        score=0.95,
    )


def test_create_context_evidence(
    retrieved_context: RetrievedContext,
) -> None:
    evidence = ContextEvidence(
        evidence_id="E1",
        context=retrieved_context,
    )

    assert evidence.evidence_id == "E1"
    assert evidence.context == retrieved_context


@pytest.mark.parametrize("evidence_id", ["", " ", "\n\t"])
def test_reject_empty_evidence_id(
    retrieved_context: RetrievedContext,
    evidence_id: str,
) -> None:
    with pytest.raises(ValueError, match="evidence_id must not be empty"):
        ContextEvidence(
            evidence_id=evidence_id,
            context=retrieved_context,
        )


def test_reject_invalid_context() -> None:
    with pytest.raises(
        TypeError,
        match="context must be a RetrievedContext",
    ):
        ContextEvidence(
            evidence_id="E1",
            context="invalid",  # type: ignore[arg-type]
        )


def test_reject_mismatched_evidence_id(
    retrieved_context: RetrievedContext,
) -> None:
    with pytest.raises(
        ValueError,
        match="evidence_id must match context.evidence_id",
    ):
        ContextEvidence(
            evidence_id="E2",
            context=retrieved_context,
        )


def test_context_evidence_is_immutable(
    retrieved_context: RetrievedContext,
) -> None:
    evidence = ContextEvidence(
        evidence_id="E1",
        context=retrieved_context,
    )

    with pytest.raises(AttributeError):
        evidence.evidence_id = "E2"  # type: ignore[misc]
