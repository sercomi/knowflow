import asyncio
from datetime import UTC, datetime
from io import BytesIO

import pymupdf

from knowflow.application.exceptions.document_extraction import (
    DocumentExtractionError,
)
from knowflow.domain.value_objects.extracted_document import ExtractedDocument
from knowflow.domain.value_objects.extracted_page import ExtractedPage


class PdfDocumentExtractor:
    async def extract(
        self,
        *,
        content: bytes,
        filename: str,
        content_type: str,
    ) -> ExtractedDocument:
        try:
            pages = await asyncio.to_thread(self._extract_pages, content)
        except (pymupdf.FileDataError, ValueError, OSError) as exc:
            raise DocumentExtractionError(
                "Unable to extract content from PDF document"
            ) from exc

        text = "\n\n".join(page.text for page in pages)

        if not text.strip():
            raise DocumentExtractionError(
                "PDF document does not contain extractable text"
            )

        return ExtractedDocument(
            text=text,
            pages=pages,
            source_filename=filename,
            content_type=content_type,
            extraction_method="pymupdf",
            extracted_at=datetime.now(UTC),
            character_count=len(text),
        )

    @staticmethod
    def _extract_pages(content: bytes) -> tuple[ExtractedPage, ...]:
        with pymupdf.open(stream=BytesIO(content), filetype="pdf") as document:
            pages: list[ExtractedPage] = []

            for page_number in range(1, document.page_count + 1):
                extracted_text = document.load_page(page_number - 1).get_text("text")

                if not isinstance(extracted_text, str):
                    raise ValueError("PDF text extraction returned an invalid type")

                pages.append(
                    ExtractedPage(
                        page_number=page_number,
                        text=extracted_text,
                    )
                )

            return tuple(pages)
