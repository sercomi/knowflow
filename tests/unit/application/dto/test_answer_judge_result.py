import pytest

from knowflow.application.dto.answer_judge_result import AnswerJudgeResult

VALID_METADATA = {
    "provider": "openai",
    "model": "gpt-4.1-mini",
    "input_tokens": 100,
    "output_tokens": 50,
    "latency_ms": 250,
}


def test_creates_result_with_valid_scores() -> None:
    result = AnswerJudgeResult(
        faithfulness=0.9,
        answer_relevancy=0.8,
        **VALID_METADATA,
    )

    assert result.faithfulness == 0.9
    assert result.answer_relevancy == 0.8


@pytest.mark.parametrize("score", [0.0, 0.5, 1.0])
def test_accepts_scores_within_valid_range(score: float) -> None:
    result = AnswerJudgeResult(
        faithfulness=score,
        answer_relevancy=score,
        **VALID_METADATA,
    )

    assert result.faithfulness == score
    assert result.answer_relevancy == score


@pytest.mark.parametrize(
    ("field", "score"),
    [
        ("faithfulness", -0.1),
        ("faithfulness", 1.1),
        ("answer_relevancy", -0.1),
        ("answer_relevancy", 1.1),
    ],
)
def test_rejects_scores_outside_valid_range(
    field: str,
    score: float,
) -> None:
    scores = {
        "faithfulness": 0.8,
        "answer_relevancy": 0.8,
        **VALID_METADATA,
    }
    scores[field] = score

    with pytest.raises(ValueError, match=f"{field} must be between"):
        AnswerJudgeResult(**scores)


@pytest.mark.parametrize(
    ("field", "score"),
    [
        ("faithfulness", True),
        ("answer_relevancy", False),
    ],
)
def test_rejects_boolean_scores(
    field: str,
    score: bool,
) -> None:
    scores = {
        "faithfulness": 0.8,
        "answer_relevancy": 0.8,
        **VALID_METADATA,
    }
    scores[field] = score

    with pytest.raises(TypeError, match=f"{field} must be a number"):
        AnswerJudgeResult(**scores)


def test_creates_result_without_citation_accuracy() -> None:
    result = AnswerJudgeResult(
        faithfulness=0.9,
        answer_relevancy=0.8,
        **VALID_METADATA,
    )

    assert result.citation_accuracy is None


def test_creates_result_with_citation_accuracy() -> None:
    result = AnswerJudgeResult(
        faithfulness=0.9,
        answer_relevancy=0.8,
        citation_accuracy=0.7,
        **VALID_METADATA,
    )

    assert result.citation_accuracy == 0.7


@pytest.mark.parametrize(
    "score",
    [-0.1, 1.1],
)
def test_rejects_invalid_citation_accuracy(score: float) -> None:
    with pytest.raises(
        ValueError,
        match="citation_accuracy must be between",
    ):
        AnswerJudgeResult(
            faithfulness=0.9,
            answer_relevancy=0.8,
            citation_accuracy=score,
            **VALID_METADATA,
        )


def test_rejects_boolean_citation_accuracy() -> None:
    with pytest.raises(
        TypeError,
        match="citation_accuracy must be a number",
    ):
        AnswerJudgeResult(
            faithfulness=0.9,
            answer_relevancy=0.8,
            citation_accuracy=True,
            **VALID_METADATA,
        )


@pytest.mark.parametrize("field", ["provider", "model"])
def test_rejects_empty_provider_or_model(field: str) -> None:
    metadata = {
        **VALID_METADATA,
        field: "   ",
    }

    with pytest.raises(ValueError, match=f"{field} must not be empty"):
        AnswerJudgeResult(
            faithfulness=0.9,
            answer_relevancy=0.8,
            **metadata,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("input_tokens", -1),
        ("output_tokens", -1),
        ("latency_ms", -1),
    ],
)
def test_rejects_negative_metadata_values(field: str, value: int) -> None:
    metadata = {
        **VALID_METADATA,
        field: value,
    }

    with pytest.raises(ValueError, match=f"{field} must be greater than"):
        AnswerJudgeResult(
            faithfulness=0.9,
            answer_relevancy=0.8,
            **metadata,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("input_tokens", True),
        ("output_tokens", False),
        ("latency_ms", 1.5),
    ],
)
def test_rejects_invalid_metadata_types(field: str, value: object) -> None:
    metadata = {
        **VALID_METADATA,
        field: value,
    }

    with pytest.raises(TypeError, match=f"{field} must be an integer"):
        AnswerJudgeResult(
            faithfulness=0.9,
            answer_relevancy=0.8,
            **metadata,
        )
