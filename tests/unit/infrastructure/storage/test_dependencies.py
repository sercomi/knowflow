from knowflow.infrastructure.storage.dependencies import get_document_storage
from knowflow.infrastructure.storage.local_document_storage import (
    LocalDocumentStorage,
)


def test_get_document_storage_returns_local_storage() -> None:
    storage = get_document_storage()

    assert isinstance(storage, LocalDocumentStorage)


def test_get_document_storage_returns_cached_instance() -> None:
    first = get_document_storage()
    second = get_document_storage()

    assert first is second
