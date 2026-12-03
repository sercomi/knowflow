from uuid import uuid4

import pytest
from sqlalchemy.exc import IntegrityError
from tests.integration.infrastructure.database.repositories.helpers import (
    create_document_version,
)

from knowflow.application.dto.embedded_document_chunk import (
    EmbeddedDocumentChunk,
)
from knowflow.domain.value_objects.document_chunk import DocumentChunk
from knowflow.domain.value_objects.embedding import Embedding
from knowflow.infrastructure.database.repositories.document_chunk_repository import (
    SqlAlchemyDocumentChunkRepository,
)


def create_embedded_chunks() -> tuple[EmbeddedDocumentChunk, ...]:
    return (
        EmbeddedDocumentChunk(
            chunk=DocumentChunk(
                content="First chunk content",
                chunk_index=0,
                start_char=0,
                end_char=19,
                page_numbers=(1,),
            ),
            embedding=Embedding(
                vector=tuple([0.1] * 1536),
                model="test-model",
            ),
        ),
        EmbeddedDocumentChunk(
            chunk=DocumentChunk(
                content="Second chunk content",
                chunk_index=1,
                start_char=20,
                end_char=40,
                page_numbers=(2,),
            ),
            embedding=Embedding(
                vector=tuple([0.2] * 1536),
                model="test-model",
            ),
        ),
    )


@pytest.mark.integration
async def test_create_and_list_chunks(
    session,
    session_factory,
    tmp_path,
) -> None:
    organization_id, version_id = await create_document_version(
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    repository = SqlAlchemyDocumentChunkRepository(session)
    chunks = create_embedded_chunks()

    await repository.create_many(
        document_version_id=version_id,
        organization_id=organization_id,
        chunks=chunks,
    )
    await session.flush()

    result = await repository.list_by_version(
        document_version_id=version_id,
        organization_id=organization_id,
    )

    assert result == chunks
    assert [item.chunk.chunk_index for item in result] == [0, 1]


@pytest.mark.integration
async def test_list_chunks_does_not_return_other_organization_chunks(
    session,
    session_factory,
    tmp_path,
) -> None:
    organization_id, version_id = await create_document_version(
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    repository = SqlAlchemyDocumentChunkRepository(session)

    await repository.create_many(
        document_version_id=version_id,
        organization_id=organization_id,
        chunks=create_embedded_chunks(),
    )
    await session.flush()

    result = await repository.list_by_version(
        document_version_id=version_id,
        organization_id=uuid4(),
    )

    assert result == ()


@pytest.mark.integration
async def test_delete_by_version(
    session,
    session_factory,
    tmp_path,
) -> None:
    organization_id, version_id = await create_document_version(
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    repository = SqlAlchemyDocumentChunkRepository(session)

    await repository.create_many(
        document_version_id=version_id,
        organization_id=organization_id,
        chunks=create_embedded_chunks(),
    )
    await session.flush()

    await repository.delete_by_version(
        document_version_id=version_id,
        organization_id=organization_id,
    )
    await session.flush()

    result = await repository.list_by_version(
        document_version_id=version_id,
        organization_id=organization_id,
    )

    assert result == ()


@pytest.mark.integration
async def test_create_many_rejects_invalid_embedding_dimensions(
    session,
    session_factory,
    tmp_path,
) -> None:
    organization_id, version_id = await create_document_version(
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    repository = SqlAlchemyDocumentChunkRepository(session)

    invalid_chunk = EmbeddedDocumentChunk(
        chunk=DocumentChunk(
            content="Invalid embedding",
            chunk_index=0,
            start_char=0,
            end_char=17,
            page_numbers=(1,),
        ),
        embedding=Embedding(
            vector=(0.1, 0.2, 0.3),
            model="test-model",
        ),
    )

    with pytest.raises(ValueError, match="1536 dimensions"):
        await repository.create_many(
            document_version_id=version_id,
            organization_id=organization_id,
            chunks=(invalid_chunk,),
        )


@pytest.mark.integration
async def test_list_by_version_returns_chunks_ordered_by_index(
    session,
    session_factory,
    tmp_path,
) -> None:
    organization_id, version_id = await create_document_version(
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    repository = SqlAlchemyDocumentChunkRepository(session)
    chunks = create_embedded_chunks()

    await repository.create_many(
        document_version_id=version_id,
        organization_id=organization_id,
        chunks=tuple(reversed(chunks)),
    )
    await session.flush()

    result = await repository.list_by_version(
        document_version_id=version_id,
        organization_id=organization_id,
    )

    assert [item.chunk.chunk_index for item in result] == [0, 1]


@pytest.mark.integration
async def test_create_many_rejects_another_organization_version(
    session,
    session_factory,
    tmp_path,
) -> None:
    organization_id, version_id = await create_document_version(
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    repository = SqlAlchemyDocumentChunkRepository(session)

    with pytest.raises(IntegrityError):
        await repository.create_many(
            document_version_id=version_id,
            organization_id=uuid4(),
            chunks=create_embedded_chunks(),
        )
        await session.flush()

    await session.rollback()

    result = await repository.list_by_version(
        document_version_id=version_id,
        organization_id=organization_id,
    )

    assert result == ()
