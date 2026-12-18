from uuid import uuid4

from knowflow.application.dto.retrieved_context import RetrievedContext
from knowflow.application.services.context_builder import ContextBuilder
from knowflow.infrastructure.llm.tiktoken_token_counter import (
    TiktokenTokenCounter,
)


def test_context_builder_with_tiktoken_counter() -> None:
    contexts = (
        RetrievedContext(
            evidence_id="E1",
            document_id=uuid4(),
            document_version_id=uuid4(),
            chunk_id=uuid4(),
            chunk_index=0,
            content="KnowFlow provides intelligent document retrieval.",
            page_numbers=(1,),
            start_char=0,
            end_char=50,
            score=0.95,
        ),
        RetrievedContext(
            evidence_id="E2",
            document_id=uuid4(),
            document_version_id=uuid4(),
            chunk_id=uuid4(),
            chunk_index=1,
            content="Retrieval results are used to build grounded answers.",
            page_numbers=(2,),
            start_char=50,
            end_char=105,
            score=0.85,
        ),
    )

    builder = ContextBuilder(token_counter=TiktokenTokenCounter())

    result = builder.build(
        contexts=contexts,
        model="gpt-4o",
        max_tokens=200,
    )

    assert result.content.startswith("[E1]")
    assert "[E2]" in result.content
    assert len(result.evidences) == 2
    assert result.token_count > 0
    assert result.token_count <= 200
