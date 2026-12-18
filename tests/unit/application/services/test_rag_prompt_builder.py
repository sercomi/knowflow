from uuid import uuid4

import pytest

from knowflow.application.dto.built_context import BuiltContext
from knowflow.application.dto.context_evidence import ContextEvidence
from knowflow.application.dto.retrieved_context import RetrievedContext
from knowflow.application.services.rag_prompt_builder import RAGPromptBuilder


@pytest.fixture
def builder() -> RAGPromptBuilder:
    return RAGPromptBuilder()


@pytest.fixture
def built_context() -> BuiltContext:
    evidence = RetrievedContext(
        evidence_id="ev_001",
        document_id=uuid4(),
        document_version_id=uuid4(),
        chunk_id=uuid4(),
        chunk_index=0,
        content="KnowFlow utiliza una arquitectura modular.",
        page_numbers=(1,),
        start_char=0,
        end_char=44,
        score=0.95,
    )

    return BuiltContext(
        content="[ev_001]\nKnowFlow utiliza una arquitectura modular.",
        evidences=(
            ContextEvidence(
                evidence_id="ev_001",
                context=evidence,
            ),
        ),
        token_count=20,
    )


def test_build_system_prompt_returns_template(
    builder: RAGPromptBuilder,
) -> None:
    prompt = builder.build_system_prompt()

    assert "document-grounded question answering assistant" in prompt
    assert "Never invent, modify, or guess evidence IDs" in prompt
    assert "Answer in the same language" in prompt


def test_build_user_prompt_replaces_variables(
    builder: RAGPromptBuilder,
    built_context: BuiltContext,
) -> None:
    prompt = builder.build_user_prompt(
        query="¿Cómo está diseñada KnowFlow?",
        context=built_context,
    )

    assert "¿Cómo está diseñada KnowFlow?" in prompt
    assert built_context.content in prompt
    assert "ev_001" in prompt
    assert "{query}" not in prompt
    assert "{context}" not in prompt
    assert "{evidence_ids}" not in prompt


def test_build_user_prompt_includes_all_evidence_ids(
    builder: RAGPromptBuilder,
) -> None:
    first = RetrievedContext(
        evidence_id="ev_001",
        document_id=uuid4(),
        document_version_id=uuid4(),
        chunk_id=uuid4(),
        chunk_index=0,
        content="First evidence.",
        page_numbers=(1,),
        start_char=0,
        end_char=15,
        score=0.95,
    )
    second = RetrievedContext(
        evidence_id="ev_002",
        document_id=uuid4(),
        document_version_id=uuid4(),
        chunk_id=uuid4(),
        chunk_index=1,
        content="Second evidence.",
        page_numbers=(2,),
        start_char=15,
        end_char=32,
        score=0.90,
    )

    context = BuiltContext(
        content=("[ev_001]\nFirst evidence.\n\n[ev_002]\nSecond evidence."),
        evidences=(
            ContextEvidence(evidence_id="ev_001", context=first),
            ContextEvidence(evidence_id="ev_002", context=second),
        ),
        token_count=30,
    )

    prompt = builder.build_user_prompt(
        query="What is documented?",
        context=context,
    )

    assert "ev_001, ev_002" in prompt


@pytest.mark.parametrize("query", ["", " ", "\n"])
def test_build_user_prompt_rejects_empty_query(
    builder: RAGPromptBuilder,
    built_context: BuiltContext,
    query: str,
) -> None:
    with pytest.raises(ValueError, match="query must not be empty"):
        builder.build_user_prompt(
            query=query,
            context=built_context,
        )


def test_get_user_prompt_template(
    builder: RAGPromptBuilder,
) -> None:
    template = builder.get_user_prompt_template()

    assert "{query}" in template
    assert "{context}" in template
    assert "{evidence_ids}" in template
