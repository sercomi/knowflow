from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status

from knowflow.application.dto.rag_config import RAGConfig
from knowflow.application.dto.rag_query import RAGQuery
from knowflow.application.exceptions.llm_provider_error import (
    LLMProviderError,
)
from knowflow.application.exceptions.llm_provider_unavailable_error import (
    LLMProviderUnavailableError,
)
from knowflow.application.services.rag_query_service import RAGQueryService
from knowflow.application.use_cases.organizations import (
    ensure_organization_membership,
)
from knowflow.config import settings
from knowflow.domain.exceptions import EntityNotFoundError
from knowflow.presentation.api.dependencies.rag import (
    get_ensure_organization_membership,
    get_rag_query_service,
)
from knowflow.presentation.api.schemas.v1.rag import (
    CitationResponse,
    RAGQueryRequest,
    RAGQueryResponse,
)
from knowflow.presentation.dependencies.auth import (
    get_active_current_user_id,
)

router = APIRouter(
    prefix="/api/v1/organizations/{organization_id}",
    tags=["rag"],
)


@router.post(
    "/query",
    response_model=RAGQueryResponse,
    status_code=status.HTTP_200_OK,
)
async def query_documents(
    organization_id: UUID,
    body: RAGQueryRequest,
    requester_id: Annotated[UUID, Depends(get_active_current_user_id)],
    authorization_use_case: Annotated[
        ensure_organization_membership.EnsureOrganizationMembership,
        Depends(get_ensure_organization_membership),
    ],
    rag_service: Annotated[
        RAGQueryService,
        Depends(get_rag_query_service),
    ],
) -> RAGQueryResponse:
    try:
        await authorization_use_case.execute(
            organization_id=organization_id,
            requester_id=requester_id,
        )
    except EntityNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Organization or membership not found",
        ) from exc

    try:
        result = await rag_service.execute(
            query=RAGQuery(
                organization_id=organization_id,
                requester_id=requester_id,
                query=body.query,
            ),
            config=RAGConfig(
                model=settings.openai_model,
                model_context_window=settings.rag_model_context_window,
                max_context_tokens=settings.rag_max_context_tokens,
                max_output_tokens=settings.rag_max_output_tokens,
                temperature=settings.rag_temperature,
                retrieval_limit=settings.rag_retrieval_limit,
            ),
        )
    except LLMProviderUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG provider is temporarily unavailable",
        ) from exc
    except LLMProviderError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="RAG provider returned an invalid response",
        ) from exc

    return RAGQueryResponse(
        answer=result.answer,
        citations=tuple(
            CitationResponse.model_validate(citation) for citation in result.citations
        ),
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        latency_ms=result.latency_ms,
        abstained=result.abstained,
    )
