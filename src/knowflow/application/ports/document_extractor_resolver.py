from typing import Protocol

from knowflow.application.ports.document_extractor import DocumentExtractor


class DocumentExtractorResolver(Protocol):
    def get_extractor(self, content_type: str) -> DocumentExtractor: ...
