from fastapi import Request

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
