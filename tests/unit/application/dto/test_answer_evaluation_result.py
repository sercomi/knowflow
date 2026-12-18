import pytest

from knowflow.application.dto.answer_evaluation_result import (
    AnswerEvaluationResult,
)


def test_creates_result_with_valid_scores() -> None:
    result = AnswerEvaluationResult(
        faithfulness=0.9,
        answer_relevancy=0.8,
        citation_accuracy=1.0,
    )

    assert result.faithfulness == 0.9
    assert result.answer_relevancy == 0.8
    assert result.citation_accuracy == 1.0


@pytest.mark.parametrize(
    "score",
    [0.0, 0.5, 1.0],
)
def test_accepts_scores_within_valid_range(score: float) -> None:
    result = AnswerEvaluationResult(
        faithfulness=score,
        answer_relevancy=score,
        citation_accuracy=score,
    )

    assert result.faithfulness == score


@pytest.mark.parametrize(
    ("field", "score"),
    [
        ("faithfulness", -0.1),
        ("faithfulness", 1.1),
        ("answer_relevancy", -0.1),
        ("answer_relevancy", 1.1),
        ("citation_accuracy", -0.1),
        ("citation_accuracy", 1.1),
    ],
)
def test_rejects_scores_outside_valid_range(
    field: str,
    score: float,
) -> None:
    scores = {
        "faithfulness": 0.8,
        "answer_relevancy": 0.8,
        "citation_accuracy": 0.8,
    }
    scores[field] = score

    with pytest.raises(ValueError, match=f"{field} must be between"):
        AnswerEvaluationResult(**scores)


@pytest.mark.parametrize(
    ("field", "score"),
    [
        ("faithfulness", True),
        ("answer_relevancy", False),
        ("citation_accuracy", True),
    ],
)
def test_rejects_boolean_scores(
    field: str,
    score: bool,
) -> None:
    scores = {
        "faithfulness": 0.8,
        "answer_relevancy": 0.8,
        "citation_accuracy": 0.8,
    }
    scores[field] = score

    with pytest.raises(TypeError, match=f"{field} must be a number"):
        AnswerEvaluationResult(**scores)
