from uuid import uuid4

import pytest

from knowflow.application.dto.built_context import BuiltContext
from knowflow.application.dto.retrieved_context import RetrievedContext
from knowflow.application.exceptions.no_evidence_fits_token_budget import (
    NoEvidenceFitsTokenBudget,
)
from knowflow.application.services.context_builder import ContextBuilder


class FakeTokenCounter:
    def count_tokens(self, text: str, model: str) -> int:
        return len(text.split())


@pytest.fixture
def context_builder() -> ContextBuilder:
    return ContextBuilder(token_counter=FakeTokenCounter())


@pytest.fixture
def contexts() -> tuple[RetrievedContext, ...]:
    return (
        RetrievedContext(
            evidence_id="E1",
            document_id=uuid4(),
            document_version_id=uuid4(),
            chunk_id=uuid4(),
            chunk_index=0,
            content="First relevant document chunk.",
            page_numbers=(1,),
            start_char=0,
            end_char=100,
            score=0.95,
        ),
        RetrievedContext(
            evidence_id="E2",
            document_id=uuid4(),
            document_version_id=uuid4(),
            chunk_id=uuid4(),
            chunk_index=1,
            content="Second relevant document chunk.",
            page_numbers=(2,),
            start_char=100,
            end_char=200,
            score=0.85,
        ),
    )


def test_build_context(
    context_builder: ContextBuilder,
    contexts: tuple[RetrievedContext, ...],
) -> None:
    result = context_builder.build(
        contexts=contexts,
        model="test-model",
        max_tokens=100,
    )

    assert isinstance(result, BuiltContext)
    assert result.content == (
        "[E1]\nFirst relevant document chunk.\n\n[E2]\nSecond relevant document chunk."
    )
    assert len(result.evidences) == 2
    assert result.token_count == len(result.content.split())


def test_build_context_preserves_retrieval_order(
    context_builder: ContextBuilder,
    contexts: tuple[RetrievedContext, ...],
) -> None:
    result = context_builder.build(
        contexts=contexts,
        model="test-model",
        max_tokens=100,
    )

    assert [item.evidence_id for item in result.evidences] == ["E1", "E2"]


def test_skip_evidence_that_exceeds_token_budget(
    context_builder: ContextBuilder,
    contexts: tuple[RetrievedContext, ...],
) -> None:
    result = context_builder.build(
        contexts=contexts,
        model="test-model",
        max_tokens=6,
    )

    assert [item.evidence_id for item in result.evidences] == ["E1"]


def test_include_later_evidence_if_it_fits(
    context_builder: ContextBuilder,
    contexts: tuple[RetrievedContext, ...],
) -> None:
    short_contexts = (
        RetrievedContext(
            evidence_id="E1",
            document_id=uuid4(),
            document_version_id=uuid4(),
            chunk_id=uuid4(),
            chunk_index=0,
            content="This evidence is too long.",
            page_numbers=(1,),
            start_char=0,
            end_char=100,
            score=0.95,
        ),
        RetrievedContext(
            evidence_id="E2",
            document_id=uuid4(),
            document_version_id=uuid4(),
            chunk_id=uuid4(),
            chunk_index=1,
            content="Short.",
            page_numbers=(2,),
            start_char=100,
            end_char=106,
            score=0.85,
        ),
    )

    result = context_builder.build(
        contexts=short_contexts,
        model="test-model",
        max_tokens=3,
    )

    assert [item.evidence_id for item in result.evidences] == ["E2"]


def test_reject_empty_model(
    context_builder: ContextBuilder,
    contexts: tuple[RetrievedContext, ...],
) -> None:
    with pytest.raises(ValueError, match="model must not be empty"):
        context_builder.build(
            contexts=contexts,
            model=" ",
            max_tokens=100,
        )


def test_reject_invalid_token_budget(
    context_builder: ContextBuilder,
    contexts: tuple[RetrievedContext, ...],
) -> None:
    with pytest.raises(
        ValueError,
        match="max_tokens must be greater than or equal to 1",
    ):
        context_builder.build(
            contexts=contexts,
            model="test-model",
            max_tokens=0,
        )


def test_reject_empty_contexts(
    context_builder: ContextBuilder,
) -> None:
    with pytest.raises(ValueError, match="contexts must not be empty"):
        context_builder.build(
            contexts=(),
            model="test-model",
            max_tokens=100,
        )


def test_reject_duplicate_evidence_ids(
    context_builder: ContextBuilder,
    contexts: tuple[RetrievedContext, ...],
) -> None:
    with pytest.raises(
        ValueError,
        match="context evidence_ids must be unique",
    ):
        context_builder.build(
            contexts=(contexts[0], contexts[0]),
            model="test-model",
            max_tokens=100,
        )


def test_reject_when_no_evidence_fits(
    context_builder: ContextBuilder,
    contexts: tuple[RetrievedContext, ...],
) -> None:
    with pytest.raises(NoEvidenceFitsTokenBudget):
        context_builder.build(
            contexts=contexts,
            model="test-model",
            max_tokens=1,
        )
