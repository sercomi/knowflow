from functools import lru_cache

from knowflow.config import settings
from knowflow.infrastructure.storage.local_document_storage import (
    LocalDocumentStorage,
)


@lru_cache
def get_document_storage() -> LocalDocumentStorage:
    return LocalDocumentStorage(
        base_path=settings.document_storage_path,
    )
