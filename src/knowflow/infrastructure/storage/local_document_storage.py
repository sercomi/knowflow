import asyncio
import os
from pathlib import Path
from uuid import UUID

from knowflow.domain.value_objects.identifiers import generate_id


class LocalDocumentStorage:
    def __init__(self, base_path: Path) -> None:
        self._base_path = base_path.resolve()

    async def save(
        self,
        *,
        content: bytes,
        content_type: str,
    ) -> str:
        if not content:
            raise ValueError("Document content cannot be empty")

        storage_key = str(generate_id())

        await asyncio.to_thread(
            self._save_sync,
            storage_key,
            content,
        )

        return storage_key

    async def open(self, storage_key: str) -> bytes:
        path = self._resolve_path(storage_key)

        return await asyncio.to_thread(path.read_bytes)

    async def delete(self, storage_key: str) -> None:
        path = self._resolve_path(storage_key)

        await asyncio.to_thread(self._delete_sync, path)

    async def exists(self, storage_key: str) -> bool:
        path = self._resolve_path(storage_key)

        return await asyncio.to_thread(path.is_file)

    def _resolve_path(self, storage_key: str) -> Path:
        try:
            identifier = UUID(storage_key)
        except (ValueError, AttributeError) as exc:
            raise ValueError("Invalid storage key") from exc

        if str(identifier) != storage_key:
            raise ValueError("Invalid storage key")

        path = (self._base_path / storage_key).resolve()

        if not path.is_relative_to(self._base_path):
            raise ValueError("Invalid storage key")

        return path

    def _save_sync(self, storage_key: str, content: bytes) -> None:
        self._base_path.mkdir(parents=True, exist_ok=True)

        path = self._resolve_path(storage_key)
        temp_path = self._base_path / f".{storage_key}.tmp"

        try:
            with temp_path.open("xb") as file:
                file.write(content)
                file.flush()
                os.fsync(file.fileno())

            os.link(temp_path, path)
            temp_path.unlink()

        except Exception:
            temp_path.unlink(missing_ok=True)
            raise

    @staticmethod
    def _delete_sync(path: Path) -> None:
        path.unlink(missing_ok=True)
