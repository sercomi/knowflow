from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from knowflow.application.use_cases.get_evaluation_comparison import (
    GetEvaluationComparison,
)
from knowflow.domain.entities.evaluation_comparison import EvaluationComparison
from knowflow.domain.enums.evaluation_comparison_status import (
    EvaluationComparisonStatus,
)
from knowflow.domain.enums.metric_comparison_status import (
    MetricComparisonStatus,
)
from knowflow.domain.value_objects.evaluation_comparison_summary import (
    EvaluationComparisonSummary,
)
from knowflow.domain.value_objects.evaluation_comparison_thresholds import (
    EvaluationComparisonThresholds,
)
from knowflow.domain.value_objects.metric_comparison import MetricComparison


@pytest.fixture
def uow():
    unit_of_work = AsyncMock()
    unit_of_work.evaluation_comparisons = AsyncMock()
    unit_of_work.__aenter__.return_value = unit_of_work
    unit_of_work.__aexit__.return_value = None
    return unit_of_work


@pytest.fixture
def use_case(uow):
    return GetEvaluationComparison(uow=uow)


@pytest.fixture
def evaluation_comparison():
    thresholds = EvaluationComparisonThresholds()

    return EvaluationComparison(
        organization_id=uuid4(),
        baseline_run_id=uuid4(),
        candidate_run_id=uuid4(),
        thresholds=thresholds,
        metrics={
            "recall": MetricComparison(
                baseline_value=0.8,
                candidate_value=0.8,
                difference=0.0,
                threshold=thresholds.recall,
                status=MetricComparisonStatus.UNCHANGED,
            ),
        },
        summary=EvaluationComparisonSummary(
            total_metrics=1,
            comparable_metrics=1,
            improved_metrics=0,
            regressed_metrics=0,
            unchanged_metrics=1,
            not_comparable_metrics=0,
            status=EvaluationComparisonStatus.UNCHANGED,
        ),
    )


@pytest.mark.asyncio
async def test_get_evaluation_comparison_returns_comparison_when_found(
    use_case,
    uow,
    evaluation_comparison,
):
    uow.evaluation_comparisons.get_by_id.return_value = evaluation_comparison

    result = await use_case.execute(
        organization_id=evaluation_comparison.organization_id,
        comparison_id=evaluation_comparison.id,
    )

    assert result is evaluation_comparison
    uow.evaluation_comparisons.get_by_id.assert_awaited_once_with(
        comparison_id=evaluation_comparison.id,
        organization_id=evaluation_comparison.organization_id,
    )


@pytest.mark.asyncio
async def test_get_evaluation_comparison_returns_none_when_not_found(
    use_case,
    uow,
):
    organization_id = uuid4()
    comparison_id = uuid4()
    uow.evaluation_comparisons.get_by_id.return_value = None

    result = await use_case.execute(
        organization_id=organization_id,
        comparison_id=comparison_id,
    )

    assert result is None
    uow.evaluation_comparisons.get_by_id.assert_awaited_once_with(
        comparison_id=comparison_id,
        organization_id=organization_id,
    )
