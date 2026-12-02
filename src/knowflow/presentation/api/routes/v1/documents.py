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

from knowflow.application.use_cases.documents.upload_document import (
    UploadDocument,
)
from knowflow.domain.exceptions import (
    DuplicateEntityError,
    EntityNotFoundError,
)
from knowflow.presentation.api.dependencies.documents import get_upload_document
from knowflow.presentation.api.schemas.v1.documents import (
    DocumentResponse,
    DocumentVersionResponse,
    UploadDocumentResponse,
)
from knowflow.presentation.dependencies.auth import (
    get_active_current_user_id,
)

router = APIRouter(
    prefix="/api/v1/organizations/{organization_id}/documents",
    tags=["documents"],
)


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
    file: Annotated[UploadFile, File()],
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
