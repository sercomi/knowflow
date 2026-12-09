from knowflow.domain.value_objects.document_chunk import DocumentChunk
from knowflow.domain.value_objects.extracted_page import ExtractedPage


class DefaultChunkPageMapper:
    _PAGE_SEPARATOR = "\n\n"

    def map_pages(
        self,
        *,
        chunks: tuple[DocumentChunk, ...],
        pages: tuple[ExtractedPage, ...],
    ) -> tuple[DocumentChunk, ...]:
        if not pages:
            return chunks

        page_intervals: list[tuple[int, int, int]] = []
        current_position = 0

        for index, page in enumerate(pages):
            start = current_position
            end = start + len(page.text)

            page_intervals.append((page.page_number, start, end))
            current_position = end

            if index < len(pages) - 1:
                current_position += len(self._PAGE_SEPARATOR)

        mapped_chunks: list[DocumentChunk] = []

        for chunk in chunks:
            page_numbers = tuple(
                page_number
                for page_number, page_start, page_end in page_intervals
                if (
                    page_start < page_end
                    and chunk.start_char < page_end
                    and chunk.end_char > page_start
                )
            )

            mapped_chunks.append(
                DocumentChunk(
                    content=chunk.content,
                    chunk_index=chunk.chunk_index,
                    start_char=chunk.start_char,
                    end_char=chunk.end_char,
                    page_numbers=page_numbers,
                )
            )

        return tuple(mapped_chunks)
