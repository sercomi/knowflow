from knowflow.application.ports.document_extractor_resolver import (
    DocumentExtractorResolver,
)
from knowflow.application.ports.document_text_normalizer import (
    DocumentTextNormalizer,
)
from knowflow.domain.value_objects.extracted_document import ExtractedDocument
from knowflow.domain.value_objects.extracted_page import ExtractedPage


class DocumentProcessingService:
    def __init__(
        self,
        *,
        extractor_resolver: DocumentExtractorResolver,
        text_normalizer: DocumentTextNormalizer,
    ) -> None:
        self._extractor_resolver = extractor_resolver
        self._text_normalizer = text_normalizer

    async def process(
        self,
        *,
        content: bytes,
        filename: str,
        content_type: str,
    ) -> ExtractedDocument:
        extractor = self._extractor_resolver.get_extractor(content_type)

        extracted = await extractor.extract(
            content=content,
            filename=filename,
            content_type=content_type,
        )

        normalized_pages = tuple(
            ExtractedPage(
                page_number=page.page_number,
                text=self._text_normalizer.normalize(page.text),
            )
            for page in extracted.pages
        )

        normalized_text = (
            "\n\n".join(page.text for page in normalized_pages)
            if normalized_pages
            else self._text_normalizer.normalize(extracted.text)
        )

        return ExtractedDocument(
            text=normalized_text,
            pages=normalized_pages,
            source_filename=extracted.source_filename,
            content_type=extracted.content_type,
            extraction_method=extracted.extraction_method,
            extracted_at=extracted.extracted_at,
            character_count=len(normalized_text),
        )
