from hashlib import sha256
from uuid import uuid4

import pytest
from sqlalchemy import update

from knowflow.application.dto.embedded_document_chunk import (
    EmbeddedDocumentChunk,
)
from knowflow.domain.value_objects.document_chunk import DocumentChunk
from knowflow.domain.value_objects.embedding import Embedding
from knowflow.infrastructure.database.models.document import DocumentModel
from knowflow.infrastructure.database.models.document_chunk import DocumentChunkModel
from knowflow.infrastructure.database.models.document_version import (
    DocumentVersionModel,
)
from knowflow.infrastructure.database.repositories.chunk_search_repository import (
    SqlAlchemyChunkSearchRepository,
)
from knowflow.infrastructure.database.repositories.document_chunk_repository import (
    SqlAlchemyDocumentChunkRepository,
)
from tests.integration.infrastructure.database.repositories.helpers import (
    create_document_version,
)


def create_embedded_chunk(
    content: str,
    *,
    chunk_index: int = 0,
    vector: tuple[float, ...] | None = None,
) -> EmbeddedDocumentChunk:
    return EmbeddedDocumentChunk(
        chunk=DocumentChunk(
            content=content,
            chunk_index=chunk_index,
            start_char=0,
            end_char=len(content),
            page_numbers=(1,),
        ),
        embedding=Embedding(
            vector=vector or tuple([0.1] * 1536),
            model="test-model",
        ),
    )


def create_searchable_chunk() -> EmbeddedDocumentChunk:
    content = "The first searchable chunk contains apples."

    return EmbeddedDocumentChunk(
        chunk=DocumentChunk(
            content=content,
            chunk_index=0,
            start_char=0,
            end_char=len(content),
            page_numbers=(1,),
        ),
        embedding=Embedding(
            vector=tuple([0.1] * 1536),
            model="test-model",
        ),
    )


def create_custom_searchable_chunk(
    *,
    chunk_index: int,
    content: str,
    start_char: int,
    embedding: tuple[float, ...],
) -> EmbeddedDocumentChunk:
    return EmbeddedDocumentChunk(
        chunk=DocumentChunk(
            content=content,
            chunk_index=chunk_index,
            start_char=start_char,
            end_char=start_char + len(content),
            page_numbers=(1,),
        ),
        embedding=Embedding(
            vector=embedding,
            model="test-model",
        ),
    )


@pytest.mark.integration
async def test_semantic_search_returns_relevant_chunks(
    session,
    session_factory,
    tmp_path,
) -> None:
    organization_id, version_id = await create_document_version(
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    chunk_repository = SqlAlchemyDocumentChunkRepository(session)
    search_repository = SqlAlchemyChunkSearchRepository(session)

    chunk = create_searchable_chunk()

    await chunk_repository.create_many(
        document_version_id=version_id,
        organization_id=organization_id,
        chunks=(chunk,),
    )
    await session.flush()

    result = await search_repository.semantic_search(
        organization_id=organization_id,
        query_embedding=chunk.embedding.vector,
        limit=5,
    )

    assert len(result) == 1
    assert result[0].document_version_id == version_id
    assert result[0].chunk_index == 0
    assert result[0].content == chunk.chunk.content
    assert result[0].score == pytest.approx(1.0)


@pytest.mark.integration
async def test_full_text_search_returns_matching_chunks(
    session,
    session_factory,
    tmp_path,
) -> None:
    organization_id, version_id = await create_document_version(
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    chunk_repository = SqlAlchemyDocumentChunkRepository(session)
    search_repository = SqlAlchemyChunkSearchRepository(session)

    chunk = create_searchable_chunk()

    await chunk_repository.create_many(
        document_version_id=version_id,
        organization_id=organization_id,
        chunks=(chunk,),
    )
    await session.flush()

    result = await search_repository.full_text_search(
        organization_id=organization_id,
        query="apples",
        limit=5,
    )

    assert len(result) == 1
    assert result[0].document_version_id == version_id
    assert result[0].chunk_index == 0
    assert result[0].content == chunk.chunk.content
    assert result[0].score > 0


@pytest.mark.integration
async def test_semantic_search_does_not_return_other_organization_chunks(
    session,
    session_factory,
    tmp_path,
) -> None:
    organization_a, version_a = await create_document_version(
        session_factory=session_factory,
        tmp_path=tmp_path,
        organization_name="Organization A",
    )
    _, version_b = await create_document_version(
        session_factory=session_factory,
        tmp_path=tmp_path,
        organization_name="Organization B",
    )

    chunk_repository = SqlAlchemyDocumentChunkRepository(session)
    search_repository = SqlAlchemyChunkSearchRepository(session)

    chunk = create_embedded_chunk("Tenant isolation test content.")

    await chunk_repository.create_many(
        document_version_id=version_a,
        organization_id=organization_a,
        chunks=(chunk,),
    )

    version_b_model = await session.get(DocumentVersionModel, version_b)
    assert version_b_model is not None

    await chunk_repository.create_many(
        document_version_id=version_b,
        organization_id=version_b_model.organization_id,
        chunks=(chunk,),
    )
    await session.flush()

    result = await search_repository.semantic_search(
        organization_id=organization_a,
        query_embedding=chunk.embedding.vector,
        limit=10,
    )

    assert len(result) == 1
    assert result[0].document_version_id == version_a


@pytest.mark.integration
async def test_semantic_search_excludes_inactive_documents(
    session,
    session_factory,
    tmp_path,
) -> None:
    organization_id, version_id = await create_document_version(
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    version = await session.get(DocumentVersionModel, version_id)
    assert version is not None

    await session.execute(
        update(DocumentModel)
        .where(DocumentModel.id == version.document_id)
        .values(is_active=False)
    )

    chunk_repository = SqlAlchemyDocumentChunkRepository(session)
    search_repository = SqlAlchemyChunkSearchRepository(session)

    chunk = create_embedded_chunk("Inactive document searchable content.")

    await chunk_repository.create_many(
        document_version_id=version_id,
        organization_id=organization_id,
        chunks=(chunk,),
    )
    await session.flush()

    result = await search_repository.semantic_search(
        organization_id=organization_id,
        query_embedding=chunk.embedding.vector,
        limit=10,
    )

    assert result == ()


@pytest.mark.integration
async def test_semantic_search_only_returns_latest_document_version(
    session,
    session_factory,
    tmp_path,
) -> None:
    organization_id, version_id = await create_document_version(
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    old_version = await session.get(DocumentVersionModel, version_id)
    assert old_version is not None

    latest_version_id = uuid4()

    latest_version = DocumentVersionModel(
        id=latest_version_id,
        document_id=old_version.document_id,
        organization_id=organization_id,
        version_number=2,
        storage_key=f"{old_version.storage_key}-v2",
        original_filename=old_version.original_filename,
        content_type=old_version.content_type,
        size_bytes=old_version.size_bytes,
        checksum_sha256=sha256(uuid4().bytes).hexdigest(),
        created_by=old_version.created_by,
    )

    session.add(latest_version)
    await session.flush()

    chunk_repository = SqlAlchemyDocumentChunkRepository(session)
    search_repository = SqlAlchemyChunkSearchRepository(session)

    old_chunk = create_embedded_chunk("Old version content.", chunk_index=0)
    latest_chunk = create_embedded_chunk("Latest version content.", chunk_index=0)

    await chunk_repository.create_many(
        document_version_id=version_id,
        organization_id=organization_id,
        chunks=(old_chunk,),
    )
    await chunk_repository.create_many(
        document_version_id=latest_version_id,
        organization_id=organization_id,
        chunks=(latest_chunk,),
    )
    await session.flush()

    result = await search_repository.semantic_search(
        organization_id=organization_id,
        query_embedding=latest_chunk.embedding.vector,
        limit=10,
    )

    assert len(result) == 1
    assert result[0].document_version_id == latest_version_id
    assert result[0].content == latest_chunk.chunk.content


@pytest.mark.integration
async def test_semantic_search_excludes_chunks_without_embeddings(
    session,
    session_factory,
    tmp_path,
) -> None:
    organization_id, version_id = await create_document_version(
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    chunk = DocumentChunkModel(
        document_version_id=version_id,
        organization_id=organization_id,
        chunk_index=0,
        content="This chunk has no embedding.",
        start_char=0,
        end_char=len("This chunk has no embedding."),
        page_numbers=[1],
        embedding=None,
        embedding_model=None,
    )

    session.add(chunk)
    await session.flush()

    search_repository = SqlAlchemyChunkSearchRepository(session)

    result = await search_repository.semantic_search(
        organization_id=organization_id,
        query_embedding=tuple([0.1] * 1536),
        limit=10,
    )

    assert result == ()


@pytest.mark.integration
async def test_semantic_search_orders_results_by_relevance(
    session,
    session_factory,
    tmp_path,
) -> None:
    organization_id, version_id = await create_document_version(
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    chunk_repository = SqlAlchemyDocumentChunkRepository(session)
    search_repository = SqlAlchemyChunkSearchRepository(session)

    query_vector = (1.0,) + (0.0,) * 1535
    relevant_vector = query_vector
    less_relevant_vector = (0.0, 1.0) + (0.0,) * 1534

    chunks = (
        create_embedded_chunk(
            "Less relevant content.",
            chunk_index=0,
            vector=less_relevant_vector,
        ),
        create_embedded_chunk(
            "Highly relevant content.",
            chunk_index=1,
            vector=relevant_vector,
        ),
    )

    await chunk_repository.create_many(
        document_version_id=version_id,
        organization_id=organization_id,
        chunks=chunks,
    )
    await session.flush()

    result = await search_repository.semantic_search(
        organization_id=organization_id,
        query_embedding=query_vector,
        limit=10,
    )

    assert len(result) == 2
    assert result[0].content == "Highly relevant content."
    assert result[1].content == "Less relevant content."
    assert result[0].score > result[1].score


@pytest.mark.integration
async def test_full_text_search_returns_empty_when_no_chunks_match(
    session,
    session_factory,
    tmp_path,
) -> None:
    organization_id, version_id = await create_document_version(
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    chunk_repository = SqlAlchemyDocumentChunkRepository(session)
    search_repository = SqlAlchemyChunkSearchRepository(session)

    chunk = create_embedded_chunk(
        "The document contains information about software engineering."
    )

    await chunk_repository.create_many(
        document_version_id=version_id,
        organization_id=organization_id,
        chunks=(chunk,),
    )
    await session.flush()

    result = await search_repository.full_text_search(
        organization_id=organization_id,
        query="quantum astronomy",
        limit=10,
    )

    assert result == ()


@pytest.mark.asyncio
async def test_hybrid_search_combines_semantic_and_full_text_results(
    session,
    session_factory,
    tmp_path,
):
    organization_id, version_id = await create_document_version(
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    chunks = (
        create_custom_searchable_chunk(
            chunk_index=0,
            content="Python programming language and software development.",
            start_char=0,
            embedding=(1.0,) + (0.0,) * 1535,
        ),
        create_custom_searchable_chunk(
            chunk_index=1,
            content="The history of computer science.",
            start_char=55,
            embedding=(0.0, 1.0) + (0.0,) * 1534,
        ),
    )

    repository = SqlAlchemyDocumentChunkRepository(session)

    await repository.create_many(
        document_version_id=version_id,
        organization_id=organization_id,
        chunks=chunks,
    )
    await session.flush()

    search_repository = SqlAlchemyChunkSearchRepository(session)

    results = await search_repository.hybrid_search(
        organization_id=organization_id,
        query="Python programming",
        query_embedding=(1.0,) + (0.0,) * 1535,
        limit=10,
    )

    assert len(results) == 2
    assert results[0].content == (
        "Python programming language and software development."
    )


@pytest.mark.asyncio
async def test_hybrid_search_does_not_return_duplicate_chunks(
    session,
    session_factory,
    tmp_path,
):
    organization_id, version_id = await create_document_version(
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    chunk = create_custom_searchable_chunk(
        chunk_index=0,
        content="Python programming language.",
        start_char=0,
        embedding=(1.0,) + (0.0,) * 1535,
    )

    repository = SqlAlchemyDocumentChunkRepository(session)

    await repository.create_many(
        document_version_id=version_id,
        organization_id=organization_id,
        chunks=(chunk,),
    )
    await session.flush()

    search_repository = SqlAlchemyChunkSearchRepository(session)

    results = await search_repository.hybrid_search(
        organization_id=organization_id,
        query="Python programming",
        query_embedding=(1.0,) + (0.0,) * 1535,
        limit=10,
    )

    assert len(results) == 1
    assert results[0].chunk_index == 0


@pytest.mark.asyncio
async def test_hybrid_search_respects_limit(
    session,
    session_factory,
    tmp_path,
):
    organization_id, version_id = await create_document_version(
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    chunks = tuple(
        create_custom_searchable_chunk(
            chunk_index=index,
            content=f"Python programming example number {index}.",
            start_char=index * 40,
            embedding=((1.0 - index * 0.1,) + (index * 0.1,) + (0.0,) * 1534),
        )
        for index in range(3)
    )

    repository = SqlAlchemyDocumentChunkRepository(session)

    await repository.create_many(
        document_version_id=version_id,
        organization_id=organization_id,
        chunks=chunks,
    )
    await session.flush()

    search_repository = SqlAlchemyChunkSearchRepository(session)

    results = await search_repository.hybrid_search(
        organization_id=organization_id,
        query="Python programming",
        query_embedding=(1.0,) + (0.0,) * 1535,
        limit=2,
    )

    assert len(results) == 2


@pytest.mark.asyncio
async def test_hybrid_search_returns_empty_when_no_results_match(
    session,
    session_factory,
    tmp_path,
):
    organization_id, _ = await create_document_version(
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    search_repository = SqlAlchemyChunkSearchRepository(session)

    results = await search_repository.hybrid_search(
        organization_id=organization_id,
        query="nonexistentterm",
        query_embedding=(1.0,) + (0.0,) * 1535,
        limit=10,
    )

    assert results == ()


@pytest.mark.asyncio
async def test_hybrid_search_enforces_organization_isolation(
    session,
    session_factory,
    tmp_path,
):
    organization_a_id, version_id = await create_document_version(
        session_factory=session_factory,
        tmp_path=tmp_path,
        organization_name="Organization A",
    )

    organization_b_id, _ = await create_document_version(
        session_factory=session_factory,
        tmp_path=tmp_path,
        organization_name="Organization B",
    )

    chunk = create_custom_searchable_chunk(
        chunk_index=0,
        content="Python programming language and software development.",
        start_char=0,
        embedding=(1.0,) + (0.0,) * 1535,
    )

    repository = SqlAlchemyDocumentChunkRepository(session)

    await repository.create_many(
        document_version_id=version_id,
        organization_id=organization_a_id,
        chunks=(chunk,),
    )
    await session.flush()

    search_repository = SqlAlchemyChunkSearchRepository(session)

    results = await search_repository.hybrid_search(
        organization_id=organization_b_id,
        query="Python programming",
        query_embedding=(1.0,) + (0.0,) * 1535,
        limit=10,
    )

    assert results == ()
