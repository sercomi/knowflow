from uuid import uuid4

import pytest

from knowflow.application.dto.built_context import BuiltContext
from knowflow.application.dto.context_evidence import ContextEvidence
from knowflow.application.dto.retrieved_context import RetrievedContext


@pytest.fixture
def evidence() -> ContextEvidence:
    context = RetrievedContext(
        evidence_id="E1",
        document_id=uuid4(),
        document_version_id=uuid4(),
        chunk_id=uuid4(),
        chunk_index=0,
        content="This is a document chunk.",
        page_numbers=(1,),
        start_char=0,
        end_char=100,
        score=0.95,
    )
    return ContextEvidence(evidence_id="E1", context=context)


def test_create_built_context(evidence: ContextEvidence) -> None:
    built_context = BuiltContext(
        content="[E1]\nThis is a document chunk.",
        evidences=(evidence,),
        token_count=12,
    )

    assert built_context.content == "[E1]\nThis is a document chunk."
    assert built_context.evidences == (evidence,)
    assert built_context.token_count == 12


def test_create_built_context_without_evidences() -> None:
    built_context = BuiltContext(
        content="No evidence available.",
        evidences=(),
        token_count=5,
    )

    assert built_context.evidences == ()


@pytest.mark.parametrize("content", ["", " ", "\n\t"])
def test_reject_empty_content(content: str) -> None:
    with pytest.raises(ValueError, match="content must not be empty"):
        BuiltContext(content=content, evidences=(), token_count=0)


def test_reject_invalid_evidence() -> None:
    with pytest.raises(
        TypeError,
        match="evidences must contain ContextEvidence instances",
    ):
        BuiltContext(
            content="Valid context",
            evidences=("invalid",),  # type: ignore[arg-type]
            token_count=1,
        )


def test_reject_negative_token_count() -> None:
    with pytest.raises(
        ValueError,
        match="token_count must be greater than or equal to 0",
    ):
        BuiltContext(
            content="Valid context",
            evidences=(),
            token_count=-1,
        )


def test_reject_duplicate_evidence_ids(
    evidence: ContextEvidence,
) -> None:
    with pytest.raises(ValueError, match="evidence_ids must be unique"):
        BuiltContext(
            content="Valid context",
            evidences=(evidence, evidence),
            token_count=10,
        )


def test_built_context_is_immutable(evidence: ContextEvidence) -> None:
    built_context = BuiltContext(
        content="Valid context",
        evidences=(evidence,),
        token_count=10,
    )

    with pytest.raises(AttributeError):
        built_context.content = "Modified context"  # type: ignore[misc]
