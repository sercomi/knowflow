from knowflow.application.exceptions.document_extraction import (
    DocumentExtractionError,
)
from knowflow.application.ports.document_extractor import DocumentExtractor
from knowflow.infrastructure.extraction.docx_extractor import (
    DocxDocumentExtractor,
)
from knowflow.infrastructure.extraction.pdf_extractor import PdfDocumentExtractor
from knowflow.infrastructure.extraction.txt_extractor import TxtDocumentExtractor


class DocumentExtractorFactory:
    def __init__(
        self,
        *,
        txt_extractor: DocumentExtractor,
        docx_extractor: DocumentExtractor,
        pdf_extractor: DocumentExtractor,
    ) -> None:
        self._extractors = {
            "text/plain": txt_extractor,
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document": (
                docx_extractor
            ),
            "application/pdf": pdf_extractor,
        }

    def get_extractor(self, content_type: str) -> DocumentExtractor:
        extractor = self._extractors.get(content_type)

        if extractor is None:
            raise DocumentExtractionError(
                f"Unsupported document content type: {content_type}"
            )

        return extractor


def create_document_extractor_factory() -> DocumentExtractorFactory:
    return DocumentExtractorFactory(
        txt_extractor=TxtDocumentExtractor(),
        docx_extractor=DocxDocumentExtractor(),
        pdf_extractor=PdfDocumentExtractor(),
    )
