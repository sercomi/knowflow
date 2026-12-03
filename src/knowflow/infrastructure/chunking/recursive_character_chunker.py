from knowflow.domain.value_objects.chunking_config import ChunkingConfig
from knowflow.domain.value_objects.document_chunk import DocumentChunk


class RecursiveCharacterDocumentChunker:
    _SEPARATORS = ("\n\n", "\n", ". ", " ", "")

    def chunk(
        self,
        text: str,
        config: ChunkingConfig,
    ) -> tuple[DocumentChunk, ...]:
        if not text.strip():
            return ()

        chunks: list[DocumentChunk] = []
        start = 0
        chunk_index = 0

        while start < len(text):
            end = min(start + config.chunk_size, len(text))

            if end < len(text):
                split_position = self._find_split_position(
                    text=text,
                    start=start,
                    end=end,
                )
                if split_position > start:
                    end = split_position

            content = text[start:end]

            if content.strip():
                chunks.append(
                    DocumentChunk(
                        content=content,
                        chunk_index=chunk_index,
                        start_char=start,
                        end_char=end,
                        page_numbers=(),
                    )
                )
                chunk_index += 1

            if end >= len(text):
                break

            next_start = max(start + 1, end - config.chunk_overlap)
            start = next_start

        return tuple(chunks)

    def _find_split_position(
        self,
        *,
        text: str,
        start: int,
        end: int,
    ) -> int:
        minimum_split_position = start + (end - start) // 2

        for separator in self._SEPARATORS:
            if not separator:
                return end

            position = text.rfind(separator, minimum_split_position, end)

            if position >= minimum_split_position:
                return position + len(separator)

        return end
