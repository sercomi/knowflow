from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from knowflow.application.exceptions.evaluation_run_not_found_error import (
    EvaluationRunNotFoundError,
)
from knowflow.application.use_cases.compare_evaluation_runs import (
    CompareEvaluationRuns,
)
from knowflow.domain.entities.evaluation_run import EvaluationRun
from knowflow.domain.entities.evaluation_run_case_result import (
    EvaluationRunCaseResult,
)
from knowflow.domain.enums.evaluation_comparison_status import (
    EvaluationComparisonStatus,
)
from knowflow.domain.enums.evaluation_run_case_status import (
    EvaluationRunCaseStatus,
)
from knowflow.domain.enums.evaluation_run_mode import EvaluationRunMode
from knowflow.domain.enums.evaluation_run_status import EvaluationRunStatus
from knowflow.domain.enums.metric_comparison_status import MetricComparisonStatus
from knowflow.domain.value_objects.answer_metrics import AnswerMetrics
from knowflow.domain.value_objects.evaluation_comparison_thresholds import (
    EvaluationComparisonThresholds,
)
from knowflow.domain.value_objects.evaluation_run_config import (
    EvaluationRunConfig,
)
from knowflow.domain.value_objects.evaluation_run_summary import (
    EvaluationRunSummary,
)
from knowflow.domain.value_objects.retrieval_metrics import RetrievalMetrics


@pytest.fixture
def organization_id():
    return uuid4()


@pytest.fixture
def dataset_id():
    return uuid4()


@pytest.fixture
def dataset_version_id():
    return uuid4()


@pytest.fixture
def config():
    return EvaluationRunConfig(snapshot={"model": "gpt-4.1-mini"})


@pytest.fixture
def uow():
    unit_of_work = AsyncMock()
    unit_of_work.evaluation_runs = AsyncMock()
    unit_of_work.evaluation_comparisons = AsyncMock()
    unit_of_work.commit = AsyncMock()
    unit_of_work.rollback = AsyncMock()
    unit_of_work.__aenter__.return_value = unit_of_work
    unit_of_work.__aexit__.return_value = None
    return unit_of_work


@pytest.fixture
def run_repository(uow):
    return uow.evaluation_runs


@pytest.fixture
def comparison_repository(uow):
    return uow.evaluation_comparisons


@pytest.fixture
def use_case(uow):
    return CompareEvaluationRuns(uow=uow)


@pytest.fixture
def completed_run(
    organization_id,
    dataset_id,
    dataset_version_id,
    config,
):
    def factory(
        *,
        mode=EvaluationRunMode.FULL,
        retrieval_metrics=None,
        answer_metrics=None,
        status=EvaluationRunStatus.COMPLETED,
        summary=None,
    ):
        case_id = uuid4()

        if mode == EvaluationRunMode.FULL:
            retrieval_metrics = retrieval_metrics or RetrievalMetrics(
                recall=0.8,
                precision=0.7,
                mrr=0.9,
                ndcg=0.85,
            )
            answer_metrics = answer_metrics or AnswerMetrics(
                faithfulness=0.9,
                answer_relevancy=0.8,
                citation_accuracy=0.85,
            )

        elif mode == EvaluationRunMode.RETRIEVAL_ONLY:
            retrieval_metrics = retrieval_metrics or RetrievalMetrics(
                recall=0.8,
                precision=0.7,
                mrr=0.9,
                ndcg=0.85,
            )
            answer_metrics = None

        elif mode == EvaluationRunMode.ANSWER_ONLY:
            retrieval_metrics = None
            answer_metrics = answer_metrics or AnswerMetrics(
                faithfulness=0.9,
                answer_relevancy=0.8,
                citation_accuracy=0.85,
            )

        result = EvaluationRunCaseResult(
            evaluation_case_id=case_id,
            status=EvaluationRunCaseStatus.SUCCESS,
            retrieval_metrics=retrieval_metrics,
            answer_metrics=answer_metrics,
        )

        if summary is None:
            summary = EvaluationRunSummary(
                total_cases=1,
                successful_cases=1,
                failed_cases=0,
                retrieval_case_count=int(retrieval_metrics is not None),
                answer_case_count=int(answer_metrics is not None),
                retrieval_metrics=retrieval_metrics,
                answer_metrics=answer_metrics,
            )

        return EvaluationRun(
            organization_id=organization_id,
            dataset_id=dataset_id,
            dataset_version_id=dataset_version_id,
            mode=mode,
            config=config,
            expected_case_ids=frozenset({case_id}),
            status=status,
            results=(result,),
            summary=summary,
            completed_at=datetime.now(UTC),
        )

    return factory


@pytest.mark.asyncio
async def test_compare_raises_when_baseline_run_does_not_exist(
    use_case,
    run_repository,
    organization_id,
):
    baseline_id = uuid4()
    candidate_id = uuid4()

    run_repository.get_by_id.side_effect = [
        None,
        None,
    ]

    with pytest.raises(EvaluationRunNotFoundError, match="Evaluation run not found"):
        await use_case.execute(
            organization_id=organization_id,
            baseline_run_id=baseline_id,
            candidate_run_id=candidate_id,
        )

    assert run_repository.get_by_id.await_count == 2


@pytest.mark.asyncio
async def test_compare_raises_when_comparing_run_with_itself(
    use_case,
    run_repository,
    organization_id,
):
    run_id = uuid4()

    with pytest.raises(
        ValueError, match="Cannot compare an evaluation run with itself"
    ):
        await use_case.execute(
            organization_id=organization_id,
            baseline_run_id=run_id,
            candidate_run_id=run_id,
        )

    run_repository.get_by_id.assert_not_awaited()


@pytest.mark.asyncio
async def test_compare_raises_when_run_is_not_finalized(
    use_case,
    run_repository,
    organization_id,
    completed_run,
):
    baseline = completed_run()
    candidate = completed_run()
    running_run = EvaluationRun(
        organization_id=baseline.organization_id,
        dataset_id=baseline.dataset_id,
        dataset_version_id=baseline.dataset_version_id,
        mode=baseline.mode,
        config=baseline.config,
        expected_case_ids=frozenset({uuid4()}),
    )

    run_repository.get_by_id.side_effect = [running_run, candidate]

    with pytest.raises(ValueError, match="Evaluation run is not finalized"):
        await use_case.execute(
            organization_id=organization_id,
            baseline_run_id=running_run.id,
            candidate_run_id=candidate.id,
        )


@pytest.mark.asyncio
async def test_compare_raises_when_runs_belong_to_different_datasets(
    use_case,
    run_repository,
    organization_id,
    completed_run,
):
    baseline = completed_run()
    candidate = replace(
        completed_run(),
        dataset_id=uuid4(),
    )

    run_repository.get_by_id.side_effect = [baseline, candidate]

    with pytest.raises(ValueError, match="different datasets"):
        await use_case.execute(
            organization_id=organization_id,
            baseline_run_id=baseline.id,
            candidate_run_id=candidate.id,
        )


@pytest.mark.asyncio
async def test_compare_raises_when_runs_belong_to_different_versions(
    use_case,
    run_repository,
    organization_id,
    completed_run,
):
    baseline = completed_run()
    candidate = replace(
        completed_run(),
        dataset_version_id=uuid4(),
    )

    run_repository.get_by_id.side_effect = [baseline, candidate]

    with pytest.raises(ValueError, match="different dataset versions"):
        await use_case.execute(
            organization_id=organization_id,
            baseline_run_id=baseline.id,
            candidate_run_id=candidate.id,
        )


@pytest.mark.asyncio
async def test_compare_raises_when_runs_have_different_modes(
    use_case,
    run_repository,
    organization_id,
    completed_run,
):
    baseline = completed_run(mode=EvaluationRunMode.FULL)
    candidate = completed_run(
        mode=EvaluationRunMode.RETRIEVAL_ONLY,
        retrieval_metrics=RetrievalMetrics(
            recall=0.8,
            precision=0.7,
            mrr=0.9,
            ndcg=0.85,
        ),
    )

    run_repository.get_by_id.side_effect = [baseline, candidate]

    with pytest.raises(ValueError, match="different modes"):
        await use_case.execute(
            organization_id=organization_id,
            baseline_run_id=baseline.id,
            candidate_run_id=candidate.id,
        )


@pytest.mark.asyncio
async def test_compare_returns_metric_differences_and_regression_status(
    use_case,
    run_repository,
    organization_id,
    completed_run,
):
    baseline = completed_run(
        retrieval_metrics=RetrievalMetrics(
            recall=0.9,
            precision=0.9,
            mrr=0.9,
            ndcg=0.9,
        ),
        answer_metrics=AnswerMetrics(
            faithfulness=0.9,
            answer_relevancy=0.9,
            citation_accuracy=0.9,
        ),
    )
    candidate = completed_run(
        retrieval_metrics=RetrievalMetrics(
            recall=0.8,
            precision=0.95,
            mrr=0.9,
            ndcg=0.9,
        ),
        answer_metrics=AnswerMetrics(
            faithfulness=0.95,
            answer_relevancy=0.9,
            citation_accuracy=0.9,
        ),
    )

    run_repository.get_by_id.side_effect = [baseline, candidate]

    comparison = await use_case.execute(
        organization_id=organization_id,
        baseline_run_id=baseline.id,
        candidate_run_id=candidate.id,
    )

    assert comparison.metrics["recall"].difference == pytest.approx(-0.1)
    assert comparison.metrics["recall"].status == MetricComparisonStatus.REGRESSION

    assert comparison.metrics["precision"].difference == pytest.approx(0.05)
    assert comparison.metrics["precision"].status == MetricComparisonStatus.IMPROVED

    assert comparison.metrics["faithfulness"].difference == pytest.approx(0.05)
    assert comparison.metrics["faithfulness"].status == MetricComparisonStatus.UNCHANGED

    assert comparison.summary.status == EvaluationComparisonStatus.REGRESSION_DETECTED


@pytest.mark.asyncio
async def test_compare_marks_missing_metrics_as_not_comparable(
    use_case,
    run_repository,
    organization_id,
    completed_run,
):
    baseline = completed_run(
        mode=EvaluationRunMode.FULL,
        retrieval_metrics=RetrievalMetrics(
            recall=0.8,
            precision=0.8,
            mrr=0.8,
            ndcg=0.8,
        ),
        answer_metrics=AnswerMetrics(
            faithfulness=0.8,
            answer_relevancy=0.8,
            citation_accuracy=0.8,
        ),
    )

    candidate = completed_run(
        mode=EvaluationRunMode.FULL,
        retrieval_metrics=RetrievalMetrics(
            recall=0.9,
            precision=0.9,
            mrr=0.9,
            ndcg=0.9,
        ),
        answer_metrics=AnswerMetrics(
            faithfulness=0.9,
            answer_relevancy=0.9,
            citation_accuracy=0.9,
        ),
    )

    baseline_result = EvaluationRunCaseResult(
        evaluation_case_id=next(iter(baseline.expected_case_ids)),
        status=EvaluationRunCaseStatus.ERROR,
        error_type="RuntimeError",
    )

    baseline = EvaluationRun(
        organization_id=baseline.organization_id,
        dataset_id=baseline.dataset_id,
        dataset_version_id=baseline.dataset_version_id,
        mode=baseline.mode,
        config=baseline.config,
        expected_case_ids=baseline.expected_case_ids,
        results=(baseline_result,),
        status=EvaluationRunStatus.COMPLETED_WITH_ERRORS,
        summary=EvaluationRunSummary(
            total_cases=1,
            successful_cases=0,
            failed_cases=1,
            retrieval_case_count=0,
            answer_case_count=0,
            retrieval_metrics=None,
            answer_metrics=None,
        ),
        completed_at=baseline.completed_at,
    )

    run_repository.get_by_id.side_effect = [baseline, candidate]

    comparison = await use_case.execute(
        organization_id=organization_id,
        baseline_run_id=baseline.id,
        candidate_run_id=candidate.id,
    )

    assert comparison.metrics["recall"].status == MetricComparisonStatus.NOT_COMPARABLE
    assert comparison.summary.status == EvaluationComparisonStatus.PARTIALLY_COMPARABLE


@pytest.mark.asyncio
async def test_compare_retrieval_only_runs_compares_only_retrieval_metrics(
    use_case,
    run_repository,
    organization_id,
    completed_run,
):
    baseline = completed_run(
        mode=EvaluationRunMode.RETRIEVAL_ONLY,
        retrieval_metrics=RetrievalMetrics(
            recall=0.8,
            precision=0.8,
            mrr=0.8,
            ndcg=0.8,
        ),
    )
    candidate = completed_run(
        mode=EvaluationRunMode.RETRIEVAL_ONLY,
        retrieval_metrics=RetrievalMetrics(
            recall=0.9,
            precision=0.9,
            mrr=0.9,
            ndcg=0.9,
        ),
    )

    run_repository.get_by_id.side_effect = [baseline, candidate]

    comparison = await use_case.execute(
        organization_id=organization_id,
        baseline_run_id=baseline.id,
        candidate_run_id=candidate.id,
    )

    assert set(comparison.metrics) == {"recall", "precision", "mrr", "ndcg"}


@pytest.mark.asyncio
async def test_compare_answer_only_runs_compares_only_answer_metrics(
    use_case,
    run_repository,
    organization_id,
    completed_run,
):
    baseline = completed_run(
        mode=EvaluationRunMode.ANSWER_ONLY,
        answer_metrics=AnswerMetrics(
            faithfulness=0.8,
            answer_relevancy=0.8,
            citation_accuracy=0.8,
        ),
    )
    candidate = completed_run(
        mode=EvaluationRunMode.ANSWER_ONLY,
        answer_metrics=AnswerMetrics(
            faithfulness=0.9,
            answer_relevancy=0.9,
            citation_accuracy=0.9,
        ),
    )

    run_repository.get_by_id.side_effect = [baseline, candidate]

    comparison = await use_case.execute(
        organization_id=organization_id,
        baseline_run_id=baseline.id,
        candidate_run_id=candidate.id,
    )

    assert set(comparison.metrics) == {
        "faithfulness",
        "answer_relevancy",
        "citation_accuracy",
    }


@pytest.mark.asyncio
async def test_compare_uses_custom_thresholds(
    use_case,
    run_repository,
    organization_id,
    completed_run,
):
    baseline = completed_run(
        retrieval_metrics=RetrievalMetrics(
            recall=0.8,
            precision=0.8,
            mrr=0.8,
            ndcg=0.8,
        ),
        answer_metrics=AnswerMetrics(
            faithfulness=0.8,
            answer_relevancy=0.8,
            citation_accuracy=0.8,
        ),
    )
    candidate = completed_run(
        retrieval_metrics=RetrievalMetrics(
            recall=0.85,
            precision=0.8,
            mrr=0.8,
            ndcg=0.8,
        ),
        answer_metrics=AnswerMetrics(
            faithfulness=0.8,
            answer_relevancy=0.8,
            citation_accuracy=0.8,
        ),
    )

    thresholds = EvaluationComparisonThresholds(recall=0.1)

    run_repository.get_by_id.side_effect = [baseline, candidate]

    comparison = await use_case.execute(
        organization_id=organization_id,
        baseline_run_id=baseline.id,
        candidate_run_id=candidate.id,
        thresholds=thresholds,
    )

    assert comparison.thresholds == thresholds
    assert comparison.metrics["recall"].threshold == 0.1
    assert comparison.metrics["recall"].status == MetricComparisonStatus.UNCHANGED


@pytest.mark.asyncio
async def test_compare_raises_when_run_belongs_to_another_organization(
    use_case,
    run_repository,
    organization_id,
    completed_run,
):
    baseline = completed_run()
    candidate = replace(
        completed_run(),
        organization_id=uuid4(),
    )

    run_repository.get_by_id.side_effect = [baseline, candidate]

    with pytest.raises(
        EvaluationRunNotFoundError,
        match="does not belong to organization",
    ):
        await use_case.execute(
            organization_id=organization_id,
            baseline_run_id=baseline.id,
            candidate_run_id=candidate.id,
        )


@pytest.mark.asyncio
async def test_compare_raises_when_run_has_no_summary(
    use_case,
    run_repository,
    organization_id,
    completed_run,
):
    baseline = completed_run()
    candidate = replace(
        completed_run(),
        status=EvaluationRunStatus.FAILED,
        summary=None,
    )

    run_repository.get_by_id.side_effect = [baseline, candidate]

    with pytest.raises(ValueError, match="Evaluation run is not finalized"):
        await use_case.execute(
            organization_id=organization_id,
            baseline_run_id=baseline.id,
            candidate_run_id=candidate.id,
        )


@pytest.mark.asyncio
async def test_compare_returns_improved_when_metrics_improve_without_regressions(
    use_case,
    run_repository,
    organization_id,
    completed_run,
):
    baseline = completed_run(
        retrieval_metrics=RetrievalMetrics(
            recall=0.7,
            precision=0.7,
            mrr=0.7,
            ndcg=0.7,
        ),
        answer_metrics=AnswerMetrics(
            faithfulness=0.7,
            answer_relevancy=0.7,
            citation_accuracy=0.7,
        ),
    )
    candidate = completed_run(
        retrieval_metrics=RetrievalMetrics(
            recall=0.9,
            precision=0.9,
            mrr=0.9,
            ndcg=0.9,
        ),
        answer_metrics=AnswerMetrics(
            faithfulness=0.9,
            answer_relevancy=0.9,
            citation_accuracy=0.9,
        ),
    )

    run_repository.get_by_id.side_effect = [baseline, candidate]

    comparison = await use_case.execute(
        organization_id=organization_id,
        baseline_run_id=baseline.id,
        candidate_run_id=candidate.id,
    )
    assert comparison.summary.status == EvaluationComparisonStatus.IMPROVED
    assert comparison.summary.total_metrics == 7
    assert comparison.summary.improved_metrics == 7
    assert comparison.summary.regressed_metrics == 0
    assert comparison.summary.not_comparable_metrics == 0


@pytest.mark.asyncio
async def test_compare_returns_unchanged_when_metric_differences_are_within_thresholds(
    use_case,
    run_repository,
    organization_id,
    completed_run,
):
    baseline = completed_run(
        retrieval_metrics=RetrievalMetrics(
            recall=0.8,
            precision=0.8,
            mrr=0.8,
            ndcg=0.8,
        ),
        answer_metrics=AnswerMetrics(
            faithfulness=0.8,
            answer_relevancy=0.8,
            citation_accuracy=0.8,
        ),
    )
    candidate = completed_run(
        retrieval_metrics=RetrievalMetrics(
            recall=0.81,
            precision=0.81,
            mrr=0.81,
            ndcg=0.81,
        ),
        answer_metrics=AnswerMetrics(
            faithfulness=0.81,
            answer_relevancy=0.81,
            citation_accuracy=0.81,
        ),
    )

    run_repository.get_by_id.side_effect = [baseline, candidate]

    comparison = await use_case.execute(
        organization_id=organization_id,
        baseline_run_id=baseline.id,
        candidate_run_id=candidate.id,
    )

    assert comparison.summary.status == EvaluationComparisonStatus.UNCHANGED
    assert comparison.summary.total_metrics == 7
    assert comparison.summary.unchanged_metrics == 7
    assert comparison.summary.improved_metrics == 0
    assert comparison.summary.regressed_metrics == 0
    assert comparison.summary.not_comparable_metrics == 0


@pytest.mark.asyncio
async def test_compare_returns_regression_detected_even_with_non_comparable_metrics(
    use_case,
    run_repository,
    organization_id,
    completed_run,
):
    baseline = completed_run()
    candidate = completed_run(
        retrieval_metrics=RetrievalMetrics(
            recall=0.5,
            precision=0.8,
            mrr=0.8,
            ndcg=0.8,
        ),
        answer_metrics=AnswerMetrics(
            faithfulness=0.8,
            answer_relevancy=0.8,
            citation_accuracy=0.8,
        ),
    )

    baseline_results = (
        EvaluationRunCaseResult(
            evaluation_case_id=next(iter(baseline.expected_case_ids)),
            status=EvaluationRunCaseStatus.ERROR,
            error_type="RuntimeError",
            retrieval_metrics=baseline.summary.retrieval_metrics,
        ),
    )

    baseline = EvaluationRun(
        organization_id=baseline.organization_id,
        dataset_id=baseline.dataset_id,
        dataset_version_id=baseline.dataset_version_id,
        mode=baseline.mode,
        config=baseline.config,
        expected_case_ids=baseline.expected_case_ids,
        results=baseline_results,
        status=EvaluationRunStatus.COMPLETED_WITH_ERRORS,
        summary=EvaluationRunSummary(
            total_cases=1,
            successful_cases=0,
            failed_cases=1,
            retrieval_case_count=1,
            answer_case_count=0,
            retrieval_metrics=baseline.summary.retrieval_metrics,
            answer_metrics=None,
        ),
        completed_at=baseline.completed_at,
    )

    run_repository.get_by_id.side_effect = [baseline, candidate]

    comparison = await use_case.execute(
        organization_id=organization_id,
        baseline_run_id=baseline.id,
        candidate_run_id=candidate.id,
    )

    assert comparison.summary.status == EvaluationComparisonStatus.REGRESSION_DETECTED
    assert comparison.summary.regressed_metrics == 3
    assert comparison.summary.improved_metrics == 1
    assert comparison.summary.not_comparable_metrics == 3


@pytest.mark.asyncio
async def test_compare_persists_comparison(
    uow,
    use_case,
    run_repository,
    comparison_repository,
    organization_id,
    completed_run,
):
    baseline = completed_run()
    candidate = completed_run()

    run_repository.get_by_id.side_effect = [baseline, candidate]

    comparison = await use_case.execute(
        organization_id=organization_id,
        baseline_run_id=baseline.id,
        candidate_run_id=candidate.id,
    )

    comparison_repository.add.assert_awaited_once_with(comparison)
    uow.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_compare_accepts_runs_completed_with_errors(
    use_case,
    run_repository,
    organization_id,
    completed_run,
):

    baseline = completed_run()
    candidate = completed_run()

    baseline = replace(
        baseline,
        status=EvaluationRunStatus.COMPLETED_WITH_ERRORS,
        results=(
            EvaluationRunCaseResult(
                evaluation_case_id=next(iter(baseline.expected_case_ids)),
                status=EvaluationRunCaseStatus.ERROR,
                error_type="RuntimeError",
            ),
        ),
        summary=EvaluationRunSummary(
            total_cases=1,
            successful_cases=0,
            failed_cases=1,
            retrieval_case_count=0,
            answer_case_count=0,
            retrieval_metrics=None,
            answer_metrics=None,
        ),
    )

    candidate = replace(
        candidate,
        status=EvaluationRunStatus.COMPLETED_WITH_ERRORS,
        results=(
            EvaluationRunCaseResult(
                evaluation_case_id=next(iter(candidate.expected_case_ids)),
                status=EvaluationRunCaseStatus.ERROR,
                error_type="RuntimeError",
            ),
        ),
        summary=EvaluationRunSummary(
            total_cases=1,
            successful_cases=0,
            failed_cases=1,
            retrieval_case_count=0,
            answer_case_count=0,
            retrieval_metrics=None,
            answer_metrics=None,
        ),
    )
    run_repository.get_by_id.side_effect = [baseline, candidate]

    comparison = await use_case.execute(
        organization_id=organization_id,
        baseline_run_id=baseline.id,
        candidate_run_id=candidate.id,
    )

    assert comparison.summary.status == (
        EvaluationComparisonStatus.PARTIALLY_COMPARABLE
    )
