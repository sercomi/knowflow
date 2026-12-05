from typing import Annotated
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
    status,
)

from knowflow.application.dto.process_document_version_command import (
    ProcessDocumentVersionCommand,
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
from knowflow.domain.exceptions import (
    DuplicateEntityError,
    EntityNotFoundError,
)
from knowflow.presentation.api.dependencies.documents import (
    get_deactivate_document,
    get_document,
    get_list_document_versions,
    get_list_documents,
    get_process_document_version,
    get_upload_document,
)
from knowflow.presentation.api.schemas.v1.documents import (
    DocumentResponse,
    DocumentVersionResponse,
    ProcessDocumentVersionResponse,
    UploadDocumentResponse,
)
from knowflow.presentation.dependencies.auth import (
    get_active_current_user_id,
)

router = APIRouter(
    prefix="/api/v1/organizations/{organization_id}/documents",
    tags=["documents"],
)


@router.get(
    "",
    response_model=list[DocumentResponse],
    status_code=status.HTTP_200_OK,
)
async def list_documents(
    organization_id: UUID,
    requester_id: Annotated[UUID, Depends(get_active_current_user_id)],
    use_case: Annotated[ListDocuments, Depends(get_list_documents)],
    offset: int = 0,
    limit: int = 20,
) -> list[DocumentResponse]:
    try:
        documents = await use_case.execute(
            organization_id=organization_id,
            requester_id=requester_id,
            offset=offset,
            limit=limit,
        )
    except EntityNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Organization or membership not found",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    return [DocumentResponse.model_validate(document) for document in documents]


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
    status_code=status.HTTP_200_OK,
)
async def get_document_details(
    organization_id: UUID,
    document_id: UUID,
    requester_id: Annotated[UUID, Depends(get_active_current_user_id)],
    use_case: Annotated[GetDocument, Depends(get_document)],
) -> DocumentResponse:
    try:
        document = await use_case.execute(
            document_id=document_id,
            organization_id=organization_id,
            requester_id=requester_id,
        )
    except EntityNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found",
        ) from exc

    return DocumentResponse.model_validate(document)


@router.get(
    "/{document_id}/versions",
    response_model=list[DocumentVersionResponse],
    status_code=status.HTTP_200_OK,
)
async def list_document_versions(
    organization_id: UUID,
    document_id: UUID,
    requester_id: Annotated[UUID, Depends(get_active_current_user_id)],
    use_case: Annotated[
        ListDocumentVersions,
        Depends(get_list_document_versions),
    ],
) -> list[DocumentVersionResponse]:
    try:
        versions = await use_case.execute(
            organization_id=organization_id,
            document_id=document_id,
            requester_id=requester_id,
        )
    except EntityNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found",
        ) from exc

    return [DocumentVersionResponse.model_validate(version) for version in versions]


@router.post(
    "",
    response_model=UploadDocumentResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        status.HTTP_200_OK: {
            "description": (
                "Document already exists. Existing document and version returned."
            ),
            "model": UploadDocumentResponse,
        },
        status.HTTP_401_UNAUTHORIZED: {
            "description": "Missing or invalid authentication."
        },
        status.HTTP_404_NOT_FOUND: {
            "description": "Organization or membership not found."
        },
        status.HTTP_409_CONFLICT: {"description": "Document conflict."},
        status.HTTP_413_CONTENT_TOO_LARGE: {
            "description": "File exceeds the maximum allowed size."
        },
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": "Invalid file or request data."
        },
    },
)
async def upload_document(
    organization_id: UUID,
    file: Annotated[
        UploadFile,
        File(description="PDF, TXT or DOCX file. Maximum size: 10 MiB."),
    ],
    requester_id: Annotated[UUID, Depends(get_active_current_user_id)],
    use_case: Annotated[UploadDocument, Depends(get_upload_document)],
    request: Request,
    response: Response,
    description: Annotated[str | None, Form()] = None,
) -> UploadDocumentResponse:

    try:
        max_size = request.app.state.max_document_size_bytes
        content = await file.read(max_size + 1)

        if len(content) > max_size:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail="File exceeds maximum allowed size",
            )

        result = await use_case.execute(
            organization_id=organization_id,
            requester_id=requester_id,
            filename=file.filename or "",
            content=content,
            description=description,
        )
    except EntityNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Organization not found",
        ) from exc
    except DuplicateEntityError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    finally:
        await file.close()

    if not result.created:
        response.status_code = status.HTTP_200_OK
    else:
        response.status_code = status.HTTP_201_CREATED

    return UploadDocumentResponse(
        document=DocumentResponse.model_validate(result.document),
        version=DocumentVersionResponse.model_validate(result.version),
        created=result.created,
    )


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def deactivate_document(
    organization_id: UUID,
    document_id: UUID,
    requester_id: Annotated[UUID, Depends(get_active_current_user_id)],
    use_case: Annotated[
        DeactivateDocument,
        Depends(get_deactivate_document),
    ],
) -> None:
    try:
        await use_case.execute(
            document_id=document_id,
            organization_id=organization_id,
            requester_id=requester_id,
        )
    except EntityNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found",
        ) from exc


@router.post(
    "/{document_id}/versions/{version_id}/process",
    response_model=ProcessDocumentVersionResponse,
    status_code=status.HTTP_200_OK,
)
async def process_document_version(
    organization_id: UUID,
    document_id: UUID,
    version_id: UUID,
    requester_id: Annotated[UUID, Depends(get_active_current_user_id)],
    authorization_use_case: Annotated[
        GetDocument,
        Depends(get_document),
    ],
    process_use_case: Annotated[
        ProcessDocumentVersion,
        Depends(get_process_document_version),
    ],
) -> ProcessDocumentVersionResponse:
    try:
        await authorization_use_case.execute(
            document_id=document_id,
            organization_id=organization_id,
            requester_id=requester_id,
        )

        result = await process_use_case.execute(
            ProcessDocumentVersionCommand(
                organization_id=organization_id,
                document_id=document_id,
                document_version_id=version_id,
            )
        )
    except EntityNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document or version not found",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    return ProcessDocumentVersionResponse(
        document_id=result.document_id,
        document_version_id=result.document_version_id,
        chunks_created=result.chunks_created,
    )
