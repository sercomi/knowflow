from typing import Protocol

from knowflow.domain.value_objects.extracted_document import (
    ExtractedDocument,
)


class DocumentExtractor(Protocol):
    async def extract(
        self,
        *,
        content: bytes,
        filename: str,
        content_type: str,
    ) -> ExtractedDocument: ...
