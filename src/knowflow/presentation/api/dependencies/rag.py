from fastapi import HTTPException, Request, status
from openai import AsyncOpenAI

from knowflow.application.services.context_builder import ContextBuilder
from knowflow.application.services.embedding_generation_service import (
    EmbeddingGenerationService,
)
from knowflow.application.services.rag_prompt_builder import RAGPromptBuilder
from knowflow.application.services.rag_query_service import RAGQueryService
from knowflow.application.services.rag_token_budget_calculator import (
    RAGTokenBudgetCalculator,
)
from knowflow.application.services.retrieval_service import RetrievalService
from knowflow.application.use_cases.organizations import (
    ensure_organization_membership,
)
from knowflow.config import settings
from knowflow.infrastructure.database.unit_of_work import (
    SqlAlchemyUnitOfWork,
)
from knowflow.infrastructure.embeddings.openai_embedding_provider_factory import (
    create_openai_embedding_provider,
)
from knowflow.infrastructure.llm.openai_llm_provider import OpenAILLMProvider
from knowflow.infrastructure.llm.tiktoken_token_counter import (
    TiktokenTokenCounter,
)
from knowflow.presentation.api.dependencies.observability import (
    get_metrics_recorder,
)


def get_rag_query_service(request: Request) -> RAGQueryService:
    client = request.app.state.openai_client

    if not isinstance(client, AsyncOpenAI):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG service is not configured",
        )

    return create_rag_query_service(
        request,
        retrieval_service=get_retrieval_service(request),
    )


def create_rag_query_service(
    request: Request,
    *,
    retrieval_service: RetrievalService,
) -> RAGQueryService:
    client = request.app.state.openai_client

    if not isinstance(client, AsyncOpenAI):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG service is not configured",
        )

    token_counter = TiktokenTokenCounter()

    return RAGQueryService(
        retrieval_service=retrieval_service,
        token_budget_calculator=RAGTokenBudgetCalculator(
            token_counter=token_counter,
        ),
        context_builder=ContextBuilder(
            token_counter=token_counter,
        ),
        prompt_builder=RAGPromptBuilder(),
        llm_provider=OpenAILLMProvider(client),
        token_counter=token_counter,
        metrics_recorder=get_metrics_recorder(request),
    )


def get_ensure_organization_membership(
    request: Request,
) -> ensure_organization_membership.EnsureOrganizationMembership:
    return ensure_organization_membership.EnsureOrganizationMembership(
        uow=SqlAlchemyUnitOfWork(request.app.state.session_factory),
    )


def get_retrieval_service(request: Request) -> RetrievalService:
    client = request.app.state.openai_client

    if not isinstance(client, AsyncOpenAI):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Retrieval service is not configured",
        )

    embedding_provider = create_openai_embedding_provider(
        settings,
        client=client,
    )

    return RetrievalService(
        uow=SqlAlchemyUnitOfWork(request.app.state.session_factory),
        embedding_service=EmbeddingGenerationService(
            provider=embedding_provider,
            batch_size=settings.embedding_batch_size,
        ),
        metrics_recorder=get_metrics_recorder(request),
    )
