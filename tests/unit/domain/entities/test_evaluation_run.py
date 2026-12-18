from dataclasses import replace
from uuid import uuid4

import pytest

from knowflow.domain.entities.evaluation_run import EvaluationRun
from knowflow.domain.entities.evaluation_run_case_result import (
    EvaluationRunCaseResult,
)
from knowflow.domain.enums.evaluation_run_case_status import (
    EvaluationRunCaseStatus,
)
from knowflow.domain.enums.evaluation_run_mode import EvaluationRunMode
from knowflow.domain.enums.evaluation_run_status import EvaluationRunStatus
from knowflow.domain.value_objects.answer_metrics import AnswerMetrics
from knowflow.domain.value_objects.evaluation_run_config import (
    EvaluationRunConfig,
)
from knowflow.domain.value_objects.retrieval_metrics import RetrievalMetrics


@pytest.fixture
def run_config() -> EvaluationRunConfig:
    return EvaluationRunConfig(
        snapshot={
            "retrieval": {"top_k": 5},
            "generation": {"model": "gpt-4.1-mini"},
        }
    )


@pytest.fixture
def run() -> EvaluationRun:
    return EvaluationRun(
        organization_id=uuid4(),
        dataset_id=uuid4(),
        dataset_version_id=uuid4(),
        mode=EvaluationRunMode.FULL,
        config=EvaluationRunConfig(snapshot={"top_k": 5}),
        expected_case_ids=frozenset({uuid4(), uuid4()}),
    )


def test_create_evaluation_run(run: EvaluationRun) -> None:
    assert run.status == EvaluationRunStatus.RUNNING
    assert len(run.expected_case_ids) == 2
    assert run.results == ()
    assert run.summary is None
    assert run.completed_at is None


def test_create_evaluation_run_rejects_empty_expected_cases(
    run_config: EvaluationRunConfig,
) -> None:
    with pytest.raises(ValueError, match="at least one case"):
        EvaluationRun(
            organization_id=uuid4(),
            dataset_id=uuid4(),
            dataset_version_id=uuid4(),
            mode=EvaluationRunMode.FULL,
            config=run_config,
            expected_case_ids=frozenset(),
        )


def test_create_evaluation_run_rejects_duplicate_result_ids(
    run_config: EvaluationRunConfig,
) -> None:
    case_id = uuid4()
    result = EvaluationRunCaseResult(
        evaluation_case_id=case_id,
        status=EvaluationRunCaseStatus.SUCCESS,
        retrieval_metrics=RetrievalMetrics(1.0, 1.0, 1.0, 1.0),
    )

    with pytest.raises(ValueError, match="duplicate case results"):
        EvaluationRun(
            organization_id=uuid4(),
            dataset_id=uuid4(),
            dataset_version_id=uuid4(),
            mode=EvaluationRunMode.FULL,
            config=run_config,
            expected_case_ids=frozenset({case_id}),
            results=(result, result),
        )


def test_create_evaluation_run_rejects_unexpected_result(
    run_config: EvaluationRunConfig,
) -> None:
    with pytest.raises(ValueError, match="unexpected evaluation case"):
        EvaluationRun(
            organization_id=uuid4(),
            dataset_id=uuid4(),
            dataset_version_id=uuid4(),
            mode=EvaluationRunMode.FULL,
            config=run_config,
            expected_case_ids=frozenset({uuid4()}),
            results=(
                EvaluationRunCaseResult(
                    evaluation_case_id=uuid4(),
                    status=EvaluationRunCaseStatus.SUCCESS,
                    retrieval_metrics=RetrievalMetrics(1.0, 1.0, 1.0, 1.0),
                ),
            ),
        )


def test_retrieval_only_run_rejects_answer_metrics(
    run_config: EvaluationRunConfig,
) -> None:
    case_id = uuid4()

    with pytest.raises(ValueError, match="cannot contain answer metrics"):
        EvaluationRun(
            organization_id=uuid4(),
            dataset_id=uuid4(),
            dataset_version_id=uuid4(),
            mode=EvaluationRunMode.RETRIEVAL_ONLY,
            config=run_config,
            expected_case_ids=frozenset({case_id}),
            results=(
                EvaluationRunCaseResult(
                    evaluation_case_id=case_id,
                    status=EvaluationRunCaseStatus.SUCCESS,
                    answer_metrics=AnswerMetrics(1.0, 1.0, 1.0),
                ),
            ),
        )


def test_answer_only_run_rejects_retrieval_metrics(
    run_config: EvaluationRunConfig,
) -> None:
    case_id = uuid4()

    with pytest.raises(ValueError, match="cannot contain retrieval metrics"):
        EvaluationRun(
            organization_id=uuid4(),
            dataset_id=uuid4(),
            dataset_version_id=uuid4(),
            mode=EvaluationRunMode.ANSWER_ONLY,
            config=run_config,
            expected_case_ids=frozenset({case_id}),
            results=(
                EvaluationRunCaseResult(
                    evaluation_case_id=case_id,
                    status=EvaluationRunCaseStatus.SUCCESS,
                    retrieval_metrics=RetrievalMetrics(1.0, 1.0, 1.0, 1.0),
                ),
            ),
        )


def test_add_result_keeps_run_running_until_all_cases_are_completed(
    run: EvaluationRun,
) -> None:
    first_case_id, _ = tuple(run.expected_case_ids)

    result = EvaluationRunCaseResult(
        evaluation_case_id=first_case_id,
        status=EvaluationRunCaseStatus.SUCCESS,
        retrieval_metrics=RetrievalMetrics(1.0, 0.8, 1.0, 0.9),
        answer_metrics=AnswerMetrics(0.9, 0.8, 1.0),
    )

    updated = run.add_result(result)

    assert updated.status == EvaluationRunStatus.RUNNING
    assert len(updated.results) == 1
    assert updated.summary is None
    assert updated.completed_at is None
    assert run.results == ()


def test_add_last_result_completes_run_and_calculates_summary(
    run: EvaluationRun,
) -> None:
    case_ids = tuple(run.expected_case_ids)

    first_result = EvaluationRunCaseResult(
        evaluation_case_id=case_ids[0],
        status=EvaluationRunCaseStatus.SUCCESS,
        retrieval_metrics=RetrievalMetrics(1.0, 0.8, 1.0, 0.9),
        answer_metrics=AnswerMetrics(0.9, 0.8, 1.0),
    )
    second_result = EvaluationRunCaseResult(
        evaluation_case_id=case_ids[1],
        status=EvaluationRunCaseStatus.SUCCESS,
        retrieval_metrics=RetrievalMetrics(0.8, 0.6, 0.5, 0.7),
        answer_metrics=AnswerMetrics(0.7, 0.6, 0.8),
    )

    updated = run.add_result(first_result).add_result(second_result)

    assert updated.status == EvaluationRunStatus.COMPLETED
    assert updated.completed_at is not None
    assert updated.summary is not None
    assert updated.summary.total_cases == 2
    assert updated.summary.successful_cases == 2
    assert updated.summary.failed_cases == 0
    assert updated.summary.retrieval_case_count == 2
    assert updated.summary.answer_case_count == 2
    assert updated.summary.retrieval_metrics is not None
    assert updated.summary.retrieval_metrics.recall == pytest.approx(0.9)
    assert updated.summary.retrieval_metrics.precision == pytest.approx(0.7)
    assert updated.summary.answer_metrics is not None
    assert updated.summary.answer_metrics.faithfulness == pytest.approx(0.8)


def test_add_result_completes_run_with_errors_and_preserves_partial_metrics(
    run: EvaluationRun,
) -> None:
    case_ids = tuple(run.expected_case_ids)

    first_result = EvaluationRunCaseResult(
        evaluation_case_id=case_ids[0],
        status=EvaluationRunCaseStatus.SUCCESS,
        retrieval_metrics=RetrievalMetrics(1.0, 0.8, 1.0, 0.9),
        answer_metrics=AnswerMetrics(0.9, 0.8, 1.0),
    )
    second_result = EvaluationRunCaseResult(
        evaluation_case_id=case_ids[1],
        status=EvaluationRunCaseStatus.ERROR,
        retrieval_metrics=RetrievalMetrics(0.8, 0.6, 0.5, 0.7),
        error_type="GenerationError",
    )

    updated = run.add_result(first_result).add_result(second_result)

    assert updated.status == EvaluationRunStatus.COMPLETED_WITH_ERRORS
    assert updated.summary is not None
    assert updated.summary.successful_cases == 1
    assert updated.summary.failed_cases == 1
    assert updated.summary.retrieval_case_count == 2
    assert updated.summary.answer_case_count == 1
    assert updated.summary.retrieval_metrics is not None
    assert updated.summary.retrieval_metrics.recall == pytest.approx(0.9)
    assert updated.summary.answer_metrics is not None
    assert updated.summary.answer_metrics.faithfulness == pytest.approx(0.9)


def test_add_result_rejects_duplicate_case(
    run: EvaluationRun,
) -> None:
    case_id = next(iter(run.expected_case_ids))
    result = EvaluationRunCaseResult(
        evaluation_case_id=case_id,
        status=EvaluationRunCaseStatus.SUCCESS,
        retrieval_metrics=RetrievalMetrics(1.0, 1.0, 1.0, 1.0),
        answer_metrics=AnswerMetrics(1.0, 1.0, 1.0),
    )

    updated = run.add_result(result)

    with pytest.raises(ValueError, match="already has a result"):
        updated.add_result(result)


def test_add_result_rejects_case_not_expected(
    run: EvaluationRun,
) -> None:
    result = EvaluationRunCaseResult(
        evaluation_case_id=uuid4(),
        status=EvaluationRunCaseStatus.SUCCESS,
        retrieval_metrics=RetrievalMetrics(1.0, 1.0, 1.0, 1.0),
        answer_metrics=AnswerMetrics(1.0, 1.0, 1.0),
    )

    with pytest.raises(ValueError, match="does not belong"):
        run.add_result(result)


def test_completed_run_rejects_additional_results(
    run: EvaluationRun,
) -> None:
    case_ids = tuple(run.expected_case_ids)

    updated = run.add_result(
        EvaluationRunCaseResult(
            evaluation_case_id=case_ids[0],
            status=EvaluationRunCaseStatus.SUCCESS,
            retrieval_metrics=RetrievalMetrics(1.0, 1.0, 1.0, 1.0),
            answer_metrics=AnswerMetrics(1.0, 1.0, 1.0),
        )
    ).add_result(
        EvaluationRunCaseResult(
            evaluation_case_id=case_ids[1],
            status=EvaluationRunCaseStatus.SUCCESS,
            retrieval_metrics=RetrievalMetrics(1.0, 1.0, 1.0, 1.0),
            answer_metrics=AnswerMetrics(1.0, 1.0, 1.0),
        )
    )

    with pytest.raises(ValueError, match="finalized"):
        updated.add_result(
            EvaluationRunCaseResult(
                evaluation_case_id=uuid4(),
                status=EvaluationRunCaseStatus.SUCCESS,
                retrieval_metrics=RetrievalMetrics(1.0, 1.0, 1.0, 1.0),
                answer_metrics=AnswerMetrics(1.0, 1.0, 1.0),
            )
        )


def test_fail_marks_running_run_as_failed(
    run: EvaluationRun,
) -> None:
    updated = run.fail()

    assert updated.status == EvaluationRunStatus.FAILED
    assert updated.completed_at is not None
    assert updated.summary is None
    assert updated.results == ()


def test_fail_rejects_already_finalized_run(
    run: EvaluationRun,
) -> None:
    case_ids = tuple(run.expected_case_ids)

    completed = run.add_result(
        EvaluationRunCaseResult(
            evaluation_case_id=case_ids[0],
            status=EvaluationRunCaseStatus.SUCCESS,
            retrieval_metrics=RetrievalMetrics(1.0, 1.0, 1.0, 1.0),
            answer_metrics=AnswerMetrics(1.0, 1.0, 1.0),
        )
    ).add_result(
        EvaluationRunCaseResult(
            evaluation_case_id=case_ids[1],
            status=EvaluationRunCaseStatus.SUCCESS,
            retrieval_metrics=RetrievalMetrics(1.0, 1.0, 1.0, 1.0),
            answer_metrics=AnswerMetrics(1.0, 1.0, 1.0),
        )
    )

    with pytest.raises(ValueError, match="Only running"):
        completed.fail()


def _create_completed_run() -> EvaluationRun:
    case_ids = tuple(uuid4() for _ in range(2))
    run = EvaluationRun(
        organization_id=uuid4(),
        dataset_id=uuid4(),
        dataset_version_id=uuid4(),
        mode=EvaluationRunMode.FULL,
        config=EvaluationRunConfig({"model": "test-model"}),
        expected_case_ids=frozenset(case_ids),
    )

    for case_id in case_ids:
        run = run.add_result(
            EvaluationRunCaseResult(
                evaluation_case_id=case_id,
                status=EvaluationRunCaseStatus.SUCCESS,
                retrieval_metrics=RetrievalMetrics(1.0, 0.8, 1.0, 0.9),
                answer_metrics=AnswerMetrics(0.9, 0.8, 1.0),
            )
        )

    return run


def test_completed_run_rejects_status_inconsistent_with_results() -> None:
    completed = _create_completed_run()

    with pytest.raises(ValueError, match="status does not match"):
        replace(
            completed,
            status=EvaluationRunStatus.COMPLETED_WITH_ERRORS,
        )


def test_completed_run_rejects_incorrect_total_case_count() -> None:
    completed = _create_completed_run()
    assert completed.summary is not None

    with pytest.raises(ValueError):
        invalid_summary = replace(completed.summary, total_cases=3)
        replace(completed, summary=invalid_summary)


def test_completed_run_rejects_incorrect_successful_case_count() -> None:
    completed = _create_completed_run()
    assert completed.summary is not None

    with pytest.raises(ValueError):
        invalid_summary = replace(completed.summary, successful_cases=1)
        replace(completed, summary=invalid_summary)


def test_completed_run_rejects_incorrect_failed_case_count() -> None:
    completed = _create_completed_run()
    assert completed.summary is not None

    with pytest.raises(ValueError):
        invalid_summary = replace(completed.summary, failed_cases=1)
        replace(completed, summary=invalid_summary)


def test_completed_run_rejects_incorrect_retrieval_metric_count() -> None:
    completed = _create_completed_run()
    assert completed.summary is not None

    invalid_summary = replace(
        completed.summary,
        retrieval_case_count=1,
    )

    with pytest.raises(ValueError, match="metric counts"):
        replace(completed, summary=invalid_summary)


def test_completed_run_rejects_incorrect_answer_metric_count() -> None:
    completed = _create_completed_run()
    assert completed.summary is not None

    invalid_summary = replace(
        completed.summary,
        answer_case_count=1,
    )

    with pytest.raises(ValueError, match="metric counts"):
        replace(completed, summary=invalid_summary)


def test_failed_run_rejects_summary() -> None:
    failed = replace(
        _create_completed_run(),
        status=EvaluationRunStatus.FAILED,
        summary=None,
    )

    with pytest.raises(ValueError, match="cannot have a summary"):
        replace(failed, summary=_create_completed_run().summary)


def test_full_run_rejects_success_without_retrieval_metrics(
    run_config: EvaluationRunConfig,
) -> None:
    case_id = uuid4()

    with pytest.raises(
        ValueError,
        match="Full runs require retrieval and answer metrics",
    ):
        EvaluationRun(
            organization_id=uuid4(),
            dataset_id=uuid4(),
            dataset_version_id=uuid4(),
            mode=EvaluationRunMode.FULL,
            config=run_config,
            expected_case_ids=frozenset({case_id}),
            results=(
                EvaluationRunCaseResult(
                    evaluation_case_id=case_id,
                    status=EvaluationRunCaseStatus.SUCCESS,
                    answer_metrics=AnswerMetrics(0.9, 0.8, 1.0),
                ),
            ),
        )


def test_full_run_rejects_success_without_answer_metrics(
    run_config: EvaluationRunConfig,
) -> None:
    case_id = uuid4()

    with pytest.raises(
        ValueError,
        match="Full runs require retrieval and answer metrics",
    ):
        EvaluationRun(
            organization_id=uuid4(),
            dataset_id=uuid4(),
            dataset_version_id=uuid4(),
            mode=EvaluationRunMode.FULL,
            config=run_config,
            expected_case_ids=frozenset({case_id}),
            results=(
                EvaluationRunCaseResult(
                    evaluation_case_id=case_id,
                    status=EvaluationRunCaseStatus.SUCCESS,
                    retrieval_metrics=RetrievalMetrics(1.0, 0.8, 1.0, 0.9),
                ),
            ),
        )


def test_retrieval_only_run_rejects_success_without_retrieval_metrics(
    run_config: EvaluationRunConfig,
) -> None:
    case_id = uuid4()

    with pytest.raises(
        ValueError,
        match="Retrieval-only runs cannot contain answer metrics",
    ):
        EvaluationRun(
            organization_id=uuid4(),
            dataset_id=uuid4(),
            dataset_version_id=uuid4(),
            mode=EvaluationRunMode.RETRIEVAL_ONLY,
            config=run_config,
            expected_case_ids=frozenset({case_id}),
            results=(
                EvaluationRunCaseResult(
                    evaluation_case_id=case_id,
                    status=EvaluationRunCaseStatus.SUCCESS,
                    answer_metrics=AnswerMetrics(0.9, 0.8, 1.0),
                ),
            ),
        )


def test_answer_only_run_rejects_success_without_answer_metrics(
    run_config: EvaluationRunConfig,
) -> None:
    case_id = uuid4()

    with pytest.raises(
        ValueError,
        match="Answer-only runs cannot contain retrieval metrics",
    ):
        EvaluationRun(
            organization_id=uuid4(),
            dataset_id=uuid4(),
            dataset_version_id=uuid4(),
            mode=EvaluationRunMode.ANSWER_ONLY,
            config=run_config,
            expected_case_ids=frozenset({case_id}),
            results=(
                EvaluationRunCaseResult(
                    evaluation_case_id=case_id,
                    status=EvaluationRunCaseStatus.SUCCESS,
                    retrieval_metrics=RetrievalMetrics(1.0, 0.8, 1.0, 0.9),
                ),
            ),
        )


def test_cancel_marks_running_run_as_cancelled(run):
    cancelled_run = run.cancel()

    assert cancelled_run.status == EvaluationRunStatus.CANCELLED
    assert cancelled_run.completed_at is not None
    assert cancelled_run.summary is None
    assert cancelled_run.results == run.results
    assert run.status == EvaluationRunStatus.RUNNING


def test_cancel_rejects_finalized_run(run):
    cancelled_run = run.cancel()

    with pytest.raises(ValueError, match="Only running"):
        cancelled_run.cancel()
