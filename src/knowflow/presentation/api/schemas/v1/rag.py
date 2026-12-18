from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RAGQueryRequest(BaseModel):
    query: str = Field(min_length=1)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be empty")
        return value


class CitationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    evidence_id: str
    document_id: UUID
    document_version_id: UUID
    chunk_id: UUID
    chunk_index: int
    content: str = Field(min_length=1)
    page_numbers: tuple[int, ...]
    start_char: int
    end_char: int


class RAGQueryResponse(BaseModel):
    answer: str
    citations: tuple[CitationResponse, ...]
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    latency_ms: int = Field(ge=0)
    abstained: bool
