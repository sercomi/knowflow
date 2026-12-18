from fastapi import Request
from openai import AsyncOpenAI

from knowflow.application.services.chunk_page_mapper import (
    DefaultChunkPageMapper,
)
from knowflow.application.services.document_chunking_service import (
    DocumentChunkingService,
)
from knowflow.application.services.document_processing_service import (
    DocumentProcessingService,
)
from knowflow.application.services.embedding_generation_service import (
    EmbeddingGenerationService,
)
from knowflow.application.use_cases.documents.deactivate_document import (
    DeactivateDocument,
)
from knowflow.application.use_cases.documents.get_document import GetDocument
from knowflow.application.use_cases.documents.list_document_versions import (
    ListDocumentVersions,
)
from knowflow.application.use_cases.documents.list_documents import ListDocuments
from knowflow.application.use_cases.documents.process_document_version import (
    ProcessDocumentVersion,
)
from knowflow.application.use_cases.documents.upload_document import (
    UploadDocument,
)
from knowflow.application.validators.document_file_validator import (
    DocumentFileValidator,
)
from knowflow.config import settings
from knowflow.domain.value_objects.chunking_config import ChunkingConfig
from knowflow.infrastructure.chunking.recursive_character_chunker import (
    RecursiveCharacterDocumentChunker,
)
from knowflow.infrastructure.database.unit_of_work import (
    SqlAlchemyUnitOfWork,
)
from knowflow.infrastructure.embeddings.openai_embedding_provider_factory import (
    create_openai_embedding_provider,
)
from knowflow.infrastructure.extraction.document_extractor_factory import (
    create_document_extractor_factory,
)
from knowflow.infrastructure.extraction.text_normalizer import (
    DefaultDocumentTextNormalizer,
)
from knowflow.presentation.api.dependencies.observability import (
    get_metrics_recorder,
)


def get_upload_document(request: Request) -> UploadDocument:
    return UploadDocument(
        uow=SqlAlchemyUnitOfWork(request.app.state.session_factory),
        storage=request.app.state.document_storage,
        validator=DocumentFileValidator(
            max_size_bytes=request.app.state.max_document_size_bytes,
        ),
    )


def get_list_documents(request: Request) -> ListDocuments:
    return ListDocuments(
        uow=SqlAlchemyUnitOfWork(request.app.state.session_factory),
    )


def get_document(request: Request) -> GetDocument:
    return GetDocument(
        uow=SqlAlchemyUnitOfWork(request.app.state.session_factory),
    )


def get_list_document_versions(
    request: Request,
) -> ListDocumentVersions:
    return ListDocumentVersions(
        uow=SqlAlchemyUnitOfWork(request.app.state.session_factory),
    )


def get_deactivate_document(request: Request) -> DeactivateDocument:
    return DeactivateDocument(
        uow=SqlAlchemyUnitOfWork(request.app.state.session_factory),
    )


def get_process_document_version(
    request: Request,
) -> ProcessDocumentVersion:
    client = request.app.state.openai_client

    if not isinstance(client, AsyncOpenAI):
        raise RuntimeError("OPENAI_API_KEY must be configured for document ingestion")

    embedding_provider = create_openai_embedding_provider(
        settings,
        client=client,
    )

    return ProcessDocumentVersion(
        read_uow=SqlAlchemyUnitOfWork(request.app.state.session_factory),
        write_uow=SqlAlchemyUnitOfWork(request.app.state.session_factory),
        storage=request.app.state.document_storage,
        processing_service=DocumentProcessingService(
            extractor_resolver=create_document_extractor_factory(),
            text_normalizer=DefaultDocumentTextNormalizer(),
        ),
        chunking_service=DocumentChunkingService(
            chunker=RecursiveCharacterDocumentChunker(),
            page_mapper=DefaultChunkPageMapper(),
            config=ChunkingConfig(),
        ),
        embedding_service=EmbeddingGenerationService(
            provider=embedding_provider,
            batch_size=settings.embedding_batch_size,
        ),
        metrics_recorder=get_metrics_recorder(request),
    )
