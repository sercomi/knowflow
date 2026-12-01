from pathlib import Path
from unittest.mock import patch
from uuid import UUID

import pytest

from knowflow.infrastructure.storage.local_document_storage import (
    LocalDocumentStorage,
)


@pytest.fixture
def storage(tmp_path: Path) -> LocalDocumentStorage:
    return LocalDocumentStorage(tmp_path / "documents")


@pytest.mark.asyncio
async def test_save_returns_storage_key(
    storage: LocalDocumentStorage,
) -> None:
    storage_key = await storage.save(
        content=b"document content",
        content_type="application/pdf",
    )

    assert UUID(storage_key)


@pytest.mark.asyncio
async def test_save_and_open_document(
    storage: LocalDocumentStorage,
) -> None:
    content = b"document content"

    storage_key = await storage.save(
        content=content,
        content_type="application/pdf",
    )

    result = await storage.open(storage_key)

    assert result == content


@pytest.mark.asyncio
async def test_exists_returns_true_for_existing_document(
    storage: LocalDocumentStorage,
) -> None:
    storage_key = await storage.save(
        content=b"document content",
        content_type="text/plain",
    )

    assert await storage.exists(storage_key) is True


@pytest.mark.asyncio
async def test_exists_returns_false_for_missing_document(
    storage: LocalDocumentStorage,
) -> None:
    assert await storage.exists("00000000-0000-0000-0000-000000000000") is False


@pytest.mark.asyncio
async def test_delete_removes_document(
    storage: LocalDocumentStorage,
) -> None:
    storage_key = await storage.save(
        content=b"document content",
        content_type="text/plain",
    )

    await storage.delete(storage_key)

    assert await storage.exists(storage_key) is False


@pytest.mark.asyncio
async def test_open_rejects_invalid_storage_key(
    storage: LocalDocumentStorage,
) -> None:
    with pytest.raises(ValueError, match="Invalid storage key"):
        await storage.open("../../etc/passwd")


@pytest.mark.asyncio
async def test_delete_rejects_invalid_storage_key(
    storage: LocalDocumentStorage,
) -> None:
    with pytest.raises(ValueError, match="Invalid storage key"):
        await storage.delete("../document.pdf")


@pytest.mark.asyncio
async def test_save_rejects_empty_content_pdf(
    storage: LocalDocumentStorage,
) -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        await storage.save(
            content=b"",
            content_type="application/pdf",
        )


@pytest.mark.asyncio
async def test_open_missing_document_raises_file_not_found(
    storage: LocalDocumentStorage,
) -> None:
    with pytest.raises(FileNotFoundError):
        await storage.open("00000000-0000-0000-0000-000000000000")


@pytest.mark.asyncio
async def test_save_creates_file_with_content(
    storage: LocalDocumentStorage,
) -> None:
    content = b"Document content"

    storage_key = await storage.save(
        content=content,
        content_type="text/plain",
    )

    assert await storage.exists(storage_key)
    assert await storage.open(storage_key) == content


@pytest.mark.asyncio
async def test_save_does_not_leave_temporary_file(
    storage: LocalDocumentStorage,
) -> None:
    storage_key = await storage.save(
        content=b"Document content",
        content_type="text/plain",
    )

    files = list(storage._base_path.iterdir())

    assert files == [storage._resolve_path(storage_key)]


@pytest.mark.asyncio
async def test_save_cleans_temporary_file_when_write_fails(
    storage: LocalDocumentStorage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_write(self, content: bytes) -> int:
        raise OSError("Disk full")

    monkeypatch.setattr("builtins.open", fail_write)

    # Path.open() utiliza io.open(), por lo que interceptamos
    # directamente el método utilizado por el almacenamiento.
    with (
        patch.object(
            Path,
            "open",
            side_effect=OSError("Disk full"),
        ),
        pytest.raises(OSError, match="Disk full"),
    ):
        await storage.save(
            content=b"Document content",
            content_type="text/plain",
        )

    assert not list(storage._base_path.glob("*.tmp"))
    assert not list(storage._base_path.glob(".*.tmp"))


@pytest.mark.asyncio
async def test_save_does_not_overwrite_existing_file(
    storage: LocalDocumentStorage,
) -> None:
    storage_key = "01900000-0000-7000-8000-000000000001"
    storage._base_path.mkdir(parents=True, exist_ok=True)

    existing_path = storage._resolve_path(storage_key)
    existing_path.write_bytes(b"Existing content")

    with (
        patch(
            "knowflow.infrastructure.storage.local_document_storage.generate_id",
            return_value=__import__("uuid").UUID(storage_key),
        ),
        pytest.raises(FileExistsError),
    ):
        await storage.save(
            content=b"New content",
            content_type="text/plain",
        )

    assert existing_path.read_bytes() == b"Existing content"


@pytest.mark.asyncio
async def test_open_returns_file_content(
    storage: LocalDocumentStorage,
) -> None:
    content = b"Document content"

    storage_key = await storage.save(
        content=content,
        content_type="text/plain",
    )

    result = await storage.open(storage_key)

    assert result == content


@pytest.mark.asyncio
async def test_delete_removes_file(
    storage: LocalDocumentStorage,
) -> None:
    storage_key = await storage.save(
        content=b"Document content",
        content_type="text/plain",
    )

    await storage.delete(storage_key)

    assert not await storage.exists(storage_key)


@pytest.mark.asyncio
async def test_delete_nonexistent_file_does_not_raise(
    storage: LocalDocumentStorage,
) -> None:
    storage_key = "01900000-0000-7000-8000-000000000001"

    await storage.delete(storage_key)

    assert not await storage.exists(storage_key)


@pytest.mark.asyncio
async def test_save_rejects_empty_content_text(
    storage: LocalDocumentStorage,
) -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        await storage.save(
            content=b"",
            content_type="text/plain",
        )


@pytest.mark.asyncio
async def test_invalid_storage_key_is_rejected(
    storage: LocalDocumentStorage,
) -> None:
    with pytest.raises(ValueError, match="Invalid storage key"):
        await storage.open("../etc/passwd")

    with pytest.raises(ValueError, match="Invalid storage key"):
        await storage.delete("../etc/passwd")
