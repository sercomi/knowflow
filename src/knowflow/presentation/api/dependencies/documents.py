from fastapi import Request

from knowflow.application.use_cases.documents.deactivate_document import (
    DeactivateDocument,
)
from knowflow.application.use_cases.documents.get_document import GetDocument
from knowflow.application.use_cases.documents.list_document_versions import (
    ListDocumentVersions,
)
from knowflow.application.use_cases.documents.list_documents import ListDocuments
from knowflow.application.use_cases.documents.upload_document import (
    UploadDocument,
)
from knowflow.application.validators.document_file_validator import (
    DocumentFileValidator,
)
from knowflow.infrastructure.database.unit_of_work import (
    SqlAlchemyUnitOfWork,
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
