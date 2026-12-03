import pytest

from knowflow.application.dto.embedded_document_chunk import EmbeddedDocumentChunk
from knowflow.domain.value_objects.document_chunk import DocumentChunk
from knowflow.domain.value_objects.embedding import Embedding


def create_chunk() -> DocumentChunk:
    return DocumentChunk(
        content="Example content",
        chunk_index=0,
        start_char=0,
        end_char=15,
        page_numbers=(1,),
    )


def create_embedding() -> Embedding:
    return Embedding(
        vector=(0.1, 0.2, 0.3),
        model="test-model",
    )


def test_creates_embedded_document_chunk() -> None:
    chunk = create_chunk()
    embedding = create_embedding()

    result = EmbeddedDocumentChunk(
        chunk=chunk,
        embedding=embedding,
    )

    assert result.chunk == chunk
    assert result.embedding == embedding


def test_rejects_invalid_chunk() -> None:
    with pytest.raises(TypeError, match="chunk must be a DocumentChunk"):
        EmbeddedDocumentChunk(
            chunk="invalid",  # type: ignore[arg-type]
            embedding=create_embedding(),
        )


def test_rejects_invalid_embedding() -> None:
    with pytest.raises(TypeError, match="embedding must be an Embedding"):
        EmbeddedDocumentChunk(
            chunk=create_chunk(),
            embedding="invalid",  # type: ignore[arg-type]
        )


def test_is_immutable() -> None:
    from dataclasses import FrozenInstanceError

    result = EmbeddedDocumentChunk(
        chunk=create_chunk(),
        embedding=create_embedding(),
    )

    with pytest.raises(FrozenInstanceError):
        result.chunk = create_chunk()  # type: ignore[misc]
