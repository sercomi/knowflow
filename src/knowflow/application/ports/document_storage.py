from typing import Protocol


class DocumentStorage(Protocol):
    async def save(
        self,
        *,
        content: bytes,
        content_type: str,
    ) -> str:
        """Store document content and return its storage key."""
        ...

    async def open(self, storage_key: str) -> bytes:
        """Retrieve document content by its storage key."""
        ...

    async def delete(self, storage_key: str) -> None:
        """Delete stored document content."""
        ...

    async def exists(self, storage_key: str) -> bool:
        """Check whether stored document content exists."""
        ...
