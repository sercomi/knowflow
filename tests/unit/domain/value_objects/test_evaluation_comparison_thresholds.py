import pytest

from knowflow.domain.value_objects.evaluation_comparison_thresholds import (
    EvaluationComparisonThresholds,
)


def test_create_thresholds_with_default_values() -> None:
    thresholds = EvaluationComparisonThresholds()

    assert thresholds.recall == 0.02
    assert thresholds.precision == 0.02
    assert thresholds.mrr == 0.02
    assert thresholds.ndcg == 0.02
    assert thresholds.faithfulness == 0.05
    assert thresholds.answer_relevancy == 0.05
    assert thresholds.citation_accuracy == 0.02


def test_create_thresholds_with_custom_values() -> None:
    thresholds = EvaluationComparisonThresholds(
        recall=0.03,
        precision=0.04,
        mrr=0.05,
        ndcg=0.06,
        faithfulness=0.07,
        answer_relevancy=0.08,
        citation_accuracy=0.09,
    )

    assert thresholds.recall == 0.03
    assert thresholds.precision == 0.04
    assert thresholds.mrr == 0.05
    assert thresholds.ndcg == 0.06
    assert thresholds.faithfulness == 0.07
    assert thresholds.answer_relevancy == 0.08
    assert thresholds.citation_accuracy == 0.09


@pytest.mark.parametrize(
    "field",
    [
        "recall",
        "precision",
        "mrr",
        "ndcg",
        "faithfulness",
        "answer_relevancy",
        "citation_accuracy",
    ],
)
@pytest.mark.parametrize("value", [-0.01, float("inf"), float("-inf"), float("nan")])
def test_reject_invalid_threshold_values(field: str, value: float) -> None:
    with pytest.raises(ValueError, match="threshold must be"):
        EvaluationComparisonThresholds(**{field: value})


@pytest.mark.parametrize(
    "field",
    [
        "recall",
        "precision",
        "mrr",
        "ndcg",
        "faithfulness",
        "answer_relevancy",
        "citation_accuracy",
    ],
)
def test_reject_boolean_threshold_values(field: str) -> None:
    with pytest.raises(ValueError, match="threshold must be"):
        EvaluationComparisonThresholds(**{field: True})


def test_accept_zero_thresholds() -> None:
    thresholds = EvaluationComparisonThresholds(
        recall=0.0,
        precision=0.0,
        mrr=0.0,
        ndcg=0.0,
        faithfulness=0.0,
        answer_relevancy=0.0,
        citation_accuracy=0.0,
    )

    assert thresholds.recall == 0.0
    assert thresholds.citation_accuracy == 0.0
