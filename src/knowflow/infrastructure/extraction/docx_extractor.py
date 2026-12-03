import asyncio
from datetime import UTC, datetime
from io import BytesIO
from zipfile import BadZipFile

from docx import Document
from docx.opc.exceptions import PackageNotFoundError

from knowflow.application.exceptions.document_extraction import (
    DocumentExtractionError,
)
from knowflow.domain.value_objects.extracted_document import ExtractedDocument


class DocxDocumentExtractor:
    async def extract(
        self,
        *,
        content: bytes,
        filename: str,
        content_type: str,
    ) -> ExtractedDocument:
        try:
            text = await asyncio.to_thread(self._extract_text, content)
        except (PackageNotFoundError, BadZipFile, ValueError, OSError) as exc:
            raise DocumentExtractionError(
                "Unable to extract content from DOCX document"
            ) from exc

        if not text.strip():
            raise DocumentExtractionError(
                "DOCX document does not contain extractable text"
            )

        return ExtractedDocument(
            text=text,
            pages=(),
            source_filename=filename,
            content_type=content_type,
            extraction_method="python-docx",
            extracted_at=datetime.now(UTC),
            character_count=len(text),
        )

    @staticmethod
    def _extract_text(content: bytes) -> str:
        document = Document(BytesIO(content))

        paragraphs = [
            paragraph.text
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]

        return "\n".join(paragraphs)
