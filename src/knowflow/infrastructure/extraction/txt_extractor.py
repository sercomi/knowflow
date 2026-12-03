import asyncio
from datetime import UTC, datetime

from knowflow.application.exceptions.document_extraction import (
    DocumentExtractionError,
)
from knowflow.domain.value_objects.extracted_document import ExtractedDocument


class TxtDocumentExtractor:
    async def extract(
        self,
        *,
        content: bytes,
        filename: str,
        content_type: str,
    ) -> ExtractedDocument:
        try:
            text = await asyncio.to_thread(content.decode, "utf-8-sig")
        except UnicodeDecodeError as exc:
            raise DocumentExtractionError(
                "TXT document must contain valid UTF-8 content"
            ) from exc

        if not text.strip():
            raise DocumentExtractionError("TXT document cannot be empty")

        return ExtractedDocument(
            text=text,
            pages=(),
            source_filename=filename,
            content_type=content_type,
            extraction_method="utf-8",
            extracted_at=datetime.now(UTC),
            character_count=len(text),
        )
