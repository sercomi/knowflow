from uuid import UUID, uuid4

import pytest

from knowflow.application.dto.citation import Citation
from knowflow.application.evaluation.citation_evaluator import CitationEvaluator

CHUNK_ID_1 = UUID("00000000-0000-0000-0000-000000000001")
CHUNK_ID_2 = UUID("00000000-0000-0000-0000-000000000002")


@pytest.fixture
def evaluator() -> CitationEvaluator:
    return CitationEvaluator()


def create_citation(chunk_id: UUID) -> Citation:
    content = f"Content for {chunk_id}."

    return Citation(
        evidence_id=f"ev_{chunk_id.hex}",
        document_id=uuid4(),
        document_version_id=uuid4(),
        chunk_id=chunk_id,
        chunk_index=0,
        content=content,
        page_numbers=(1,),
        start_char=0,
        end_char=len(content),
    )


def test_returns_one_when_no_citations_are_expected_or_generated(
    evaluator: CitationEvaluator,
) -> None:
    result = evaluator.evaluate((), frozenset())

    assert result == 1.0


def test_returns_zero_when_expected_citations_are_missing(
    evaluator: CitationEvaluator,
) -> None:
    result = evaluator.evaluate((), frozenset({str(CHUNK_ID_1)}))

    assert result == 0.0


def test_returns_zero_when_no_citations_are_expected(
    evaluator: CitationEvaluator,
) -> None:
    result = evaluator.evaluate(
        (create_citation(CHUNK_ID_1),),
        frozenset(),
    )

    assert result == 0.0


def test_returns_one_when_all_citations_match(
    evaluator: CitationEvaluator,
) -> None:
    result = evaluator.evaluate(
        (
            create_citation(CHUNK_ID_1),
            create_citation(CHUNK_ID_2),
        ),
        frozenset({str(CHUNK_ID_1), str(CHUNK_ID_2)}),
    )

    assert result == 1.0


def test_calculates_f1_when_generated_citations_include_extras(
    evaluator: CitationEvaluator,
) -> None:
    result = evaluator.evaluate(
        (
            create_citation(CHUNK_ID_1),
            create_citation(CHUNK_ID_2),
        ),
        frozenset({str(CHUNK_ID_1)}),
    )

    assert result == pytest.approx(2 / 3)


def test_calculates_f1_when_expected_citations_are_missing(
    evaluator: CitationEvaluator,
) -> None:
    result = evaluator.evaluate(
        (create_citation(CHUNK_ID_1),),
        frozenset({str(CHUNK_ID_1), str(CHUNK_ID_2)}),
    )

    assert result == pytest.approx(2 / 3)


def test_returns_zero_when_there_are_no_matching_citations(
    evaluator: CitationEvaluator,
) -> None:
    result = evaluator.evaluate(
        (create_citation(CHUNK_ID_1),),
        frozenset({str(CHUNK_ID_2)}),
    )

    assert result == 0.0


def test_ignores_duplicate_generated_citations(
    evaluator: CitationEvaluator,
) -> None:
    result = evaluator.evaluate(
        (
            create_citation(CHUNK_ID_1),
            create_citation(CHUNK_ID_1),
        ),
        frozenset({str(CHUNK_ID_1)}),
    )

    assert result == 1.0
