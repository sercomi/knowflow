import asyncio
import logging
from datetime import UTC, datetime
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from knowflow.application.dto.evaluation_pipeline_result import (
    EvaluationPipelineResult,
)
from knowflow.application.exceptions.evaluation_dataset_not_found_error import (
    EvaluationDatasetNotFoundError,
)
from knowflow.application.use_cases.execute_evaluation_run import (
    ExecuteEvaluationRun,
)
from knowflow.domain.entities.evaluation_dataset import EvaluationDataset
from knowflow.domain.entities.evaluation_dataset_case import (
    EvaluationDatasetCase,
)
from knowflow.domain.entities.evaluation_dataset_version import (
    EvaluationDatasetVersion,
    EvaluationDatasetVersionStatus,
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
def organization_id():
    return uuid4()


@pytest.fixture
def dataset_id():
    return uuid4()


@pytest.fixture
def config():
    return EvaluationRunConfig(
        snapshot={
            "retrieval": {
                "top_k": 5,
            },
            "generation": {
                "model": "gpt-4.1-mini",
            },
        },
    )


@pytest.fixture
def published_dataset(organization_id, dataset_id):
    cases = (
        EvaluationDatasetCase(
            organization_id=organization_id,
            query="How does KnowFlow work?",
        ),
        EvaluationDatasetCase(
            organization_id=organization_id,
            query="How are documents processed?",
        ),
    )

    version = EvaluationDatasetVersion(
        dataset_id=dataset_id,
        organization_id=organization_id,
        version_number=1,
        cases=cases,
        status=EvaluationDatasetVersionStatus.PUBLISHED,
        published_at=datetime.now(UTC),
    )

    return EvaluationDataset(
        id=dataset_id,
        organization_id=organization_id,
        name="KnowFlow evaluation",
        versions=(version,),
    )


@pytest.fixture
def uow():
    unit_of_work = AsyncMock()
    unit_of_work.evaluation_datasets = AsyncMock()
    unit_of_work.evaluation_runs = AsyncMock()
    unit_of_work.commit = AsyncMock()
    unit_of_work.rollback = AsyncMock()
    unit_of_work.__aenter__.return_value = unit_of_work
    unit_of_work.__aexit__.return_value = None
    return unit_of_work


@pytest.fixture
def dataset_repository(uow):
    return uow.evaluation_datasets


@pytest.fixture
def run_repository(uow):
    return uow.evaluation_runs


@pytest.fixture
def pipeline_executor():
    return AsyncMock()


@pytest.fixture
def use_case(uow, pipeline_executor):
    return ExecuteEvaluationRun(
        uow=uow,
        pipeline_executor=pipeline_executor,
    )


@pytest.mark.asyncio
async def test_execute_raises_when_dataset_does_not_exist(
    use_case,
    dataset_repository,
    run_repository,
    organization_id,
    dataset_id,
    config,
):
    dataset_repository.get_by_id.return_value = None

    with pytest.raises(
        EvaluationDatasetNotFoundError, match="Evaluation dataset not found"
    ):
        await use_case.execute(
            organization_id=organization_id,
            dataset_id=dataset_id,
            mode=EvaluationRunMode.FULL,
            config=config,
        )

    run_repository.add.assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_raises_when_dataset_has_no_published_version(
    use_case,
    dataset_repository,
    run_repository,
    organization_id,
    dataset_id,
    config,
):
    dataset_repository.get_by_id.return_value = EvaluationDataset(
        id=dataset_id,
        organization_id=organization_id,
        name="Draft dataset",
    )

    with pytest.raises(
        ValueError,
        match="Evaluation dataset has no published version",
    ):
        await use_case.execute(
            organization_id=organization_id,
            dataset_id=dataset_id,
            mode=EvaluationRunMode.FULL,
            config=config,
        )

    run_repository.add.assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_raises_when_published_version_has_no_cases(
    use_case,
    dataset_repository,
    run_repository,
    organization_id,
    dataset_id,
    config,
):
    version = EvaluationDatasetVersion(
        dataset_id=dataset_id,
        organization_id=organization_id,
        version_number=1,
        status=EvaluationDatasetVersionStatus.PUBLISHED,
        published_at=datetime.now(UTC),
    )

    dataset_repository.get_by_id.return_value = EvaluationDataset(
        id=dataset_id,
        organization_id=organization_id,
        name="Empty dataset",
        versions=(version,),
    )

    with pytest.raises(
        ValueError,
        match="Published evaluation dataset version has no cases",
    ):
        await use_case.execute(
            organization_id=organization_id,
            dataset_id=dataset_id,
            mode=EvaluationRunMode.FULL,
            config=config,
        )

    run_repository.add.assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_creates_and_persists_evaluation_run(
    use_case,
    dataset_repository,
    run_repository,
    pipeline_executor,
    organization_id,
    dataset_id,
    config,
    published_dataset,
):
    dataset_repository.get_by_id.return_value = published_dataset
    pipeline_executor.execute.return_value = EvaluationPipelineResult(
        retrieval_metrics=RetrievalMetrics(
            recall=0.8,
            precision=0.6,
            mrr=0.9,
            ndcg=0.85,
        ),
        answer_metrics=AnswerMetrics(
            faithfulness=0.9,
            answer_relevancy=0.8,
            citation_accuracy=0.75,
        ),
    )

    result = await use_case.execute(
        organization_id=organization_id,
        dataset_id=dataset_id,
        mode=EvaluationRunMode.FULL,
        config=config,
    )

    assert result.status == EvaluationRunStatus.COMPLETED
    assert len(result.results) == 2
    assert result.summary.total_cases == 2

    run_repository.add.assert_awaited_once()
    assert run_repository.update.await_count == 2
    assert pipeline_executor.execute.await_count == 2


@pytest.mark.asyncio
async def test_execute_continues_when_a_case_fails(
    use_case,
    dataset_repository,
    run_repository,
    pipeline_executor,
    organization_id,
    dataset_id,
    config,
    published_dataset,
):
    dataset_repository.get_by_id.return_value = published_dataset

    pipeline_executor.execute.side_effect = [
        RuntimeError("Provider unavailable"),
        EvaluationPipelineResult(
            retrieval_metrics=RetrievalMetrics(
                recall=0.8,
                precision=0.6,
                mrr=0.9,
                ndcg=0.85,
            ),
            answer_metrics=AnswerMetrics(
                faithfulness=0.9,
                answer_relevancy=0.8,
                citation_accuracy=0.75,
            ),
        ),
    ]

    result = await use_case.execute(
        organization_id=organization_id,
        dataset_id=dataset_id,
        mode=EvaluationRunMode.FULL,
        config=config,
    )

    assert result.status == EvaluationRunStatus.COMPLETED_WITH_ERRORS
    assert len(result.results) == 2

    failed_result = next(
        item for item in result.results if item.status == EvaluationRunCaseStatus.ERROR
    )
    successful_result = next(
        item
        for item in result.results
        if item.status == EvaluationRunCaseStatus.SUCCESS
    )

    assert failed_result.error_type == "RuntimeError"
    assert successful_result.retrieval_metrics is not None
    assert successful_result.answer_metrics is not None

    assert pipeline_executor.execute.await_count == 2
    assert run_repository.update.await_count == 2


@pytest.mark.asyncio
async def test_execute_completes_with_errors_when_all_cases_fail(
    use_case,
    dataset_repository,
    run_repository,
    pipeline_executor,
    organization_id,
    dataset_id,
    config,
    published_dataset,
):
    dataset_repository.get_by_id.return_value = published_dataset
    pipeline_executor.execute.side_effect = RuntimeError("Provider unavailable")

    result = await use_case.execute(
        organization_id=organization_id,
        dataset_id=dataset_id,
        mode=EvaluationRunMode.FULL,
        config=config,
    )

    assert result.status == EvaluationRunStatus.COMPLETED_WITH_ERRORS
    assert len(result.results) == 2
    assert result.summary.successful_cases == 0
    assert result.summary.failed_cases == 2
    assert result.summary.retrieval_metrics is None
    assert result.summary.answer_metrics is None

    assert all(item.status == EvaluationRunCaseStatus.ERROR for item in result.results)

    assert pipeline_executor.execute.await_count == 2
    assert run_repository.update.await_count == 2


@pytest.mark.asyncio
async def test_execute_supports_retrieval_only_mode(
    use_case,
    dataset_repository,
    run_repository,
    pipeline_executor,
    organization_id,
    dataset_id,
    config,
    published_dataset,
):
    dataset_repository.get_by_id.return_value = published_dataset
    pipeline_executor.execute.return_value = EvaluationPipelineResult(
        retrieval_metrics=RetrievalMetrics(
            recall=0.8,
            precision=0.6,
            mrr=0.9,
            ndcg=0.85,
        ),
    )

    result = await use_case.execute(
        organization_id=organization_id,
        dataset_id=dataset_id,
        mode=EvaluationRunMode.RETRIEVAL_ONLY,
        config=config,
    )

    assert result.status == EvaluationRunStatus.COMPLETED
    assert len(result.results) == 2

    for item in result.results:
        assert item.retrieval_metrics is not None
        assert item.answer_metrics is None

    assert result.summary.retrieval_case_count == 2
    assert result.summary.answer_case_count == 0
    assert run_repository.update.await_count == 2


@pytest.mark.asyncio
async def test_execute_supports_answer_only_mode(
    use_case,
    dataset_repository,
    run_repository,
    pipeline_executor,
    organization_id,
    dataset_id,
    config,
    published_dataset,
):
    dataset_repository.get_by_id.return_value = published_dataset
    pipeline_executor.execute.return_value = EvaluationPipelineResult(
        answer_metrics=AnswerMetrics(
            faithfulness=0.9,
            answer_relevancy=0.8,
            citation_accuracy=0.75,
        ),
    )

    result = await use_case.execute(
        organization_id=organization_id,
        dataset_id=dataset_id,
        mode=EvaluationRunMode.ANSWER_ONLY,
        config=config,
    )

    assert result.status == EvaluationRunStatus.COMPLETED
    assert len(result.results) == 2

    for item in result.results:
        assert item.retrieval_metrics is None
        assert item.answer_metrics is not None

    assert result.summary.retrieval_case_count == 0
    assert result.summary.answer_case_count == 2
    assert run_repository.update.await_count == 2


@pytest.mark.asyncio
async def test_execute_marks_run_as_failed_when_persistence_fails(
    use_case,
    dataset_repository,
    run_repository,
    pipeline_executor,
    organization_id,
    dataset_id,
    config,
    published_dataset,
):
    run_repository.get_by_id.side_effect = lambda **_: (
        run_repository.update.await_args.args[0]
        if run_repository.update.await_count
        else run_repository.add.await_args.args[0]
    )
    dataset_repository.get_by_id.return_value = published_dataset
    pipeline_executor.execute.return_value = EvaluationPipelineResult(
        retrieval_metrics=RetrievalMetrics(
            recall=0.8,
            precision=0.6,
            mrr=0.9,
            ndcg=0.85,
        ),
        answer_metrics=AnswerMetrics(
            faithfulness=0.9,
            answer_relevancy=0.8,
            citation_accuracy=0.75,
        ),
    )
    run_repository.update.side_effect = [
        RuntimeError("Persistence failed"),
        None,
    ]

    with pytest.raises(RuntimeError, match="Persistence failed"):
        await use_case.execute(
            organization_id=organization_id,
            dataset_id=dataset_id,
            mode=EvaluationRunMode.FULL,
            config=config,
        )

    assert run_repository.update.await_count == 2

    failed_run = run_repository.update.await_args_list[1].args[0]

    assert failed_run.status == EvaluationRunStatus.FAILED
    assert failed_run.completed_at is not None
    assert failed_run.summary is None


@pytest.mark.asyncio
async def test_execute_preserves_original_error_when_failure_persistence_fails(
    use_case,
    dataset_repository,
    run_repository,
    organization_id,
    dataset_id,
    config,
    published_dataset,
):
    run_repository.get_by_id.side_effect = lambda **_: (
        run_repository.update.await_args.args[0]
        if run_repository.update.await_count
        else run_repository.add.await_args.args[0]
    )
    dataset_repository.get_by_id.return_value = published_dataset

    original_error = RuntimeError("Original persistence failure")
    run_repository.update.side_effect = [
        original_error,
        RuntimeError("Failed to persist FAILED status"),
    ]

    with pytest.raises(RuntimeError, match="Original persistence failure"):
        await use_case.execute(
            organization_id=organization_id,
            dataset_id=dataset_id,
            mode=EvaluationRunMode.FULL,
            config=config,
        )

    assert run_repository.update.await_count == 2


@pytest.mark.asyncio
async def test_execute_records_error_when_full_mode_returns_incomplete_metrics(
    use_case,
    dataset_repository,
    run_repository,
    pipeline_executor,
    organization_id,
    dataset_id,
    config,
    published_dataset,
):
    dataset_repository.get_by_id.return_value = published_dataset
    pipeline_executor.execute.return_value = EvaluationPipelineResult(
        retrieval_metrics=RetrievalMetrics(
            recall=0.8,
            precision=0.6,
            mrr=0.9,
            ndcg=0.85,
        ),
    )

    result = await use_case.execute(
        organization_id=organization_id,
        dataset_id=dataset_id,
        mode=EvaluationRunMode.FULL,
        config=config,
    )

    assert result.status == EvaluationRunStatus.COMPLETED_WITH_ERRORS
    assert all(item.status == EvaluationRunCaseStatus.ERROR for item in result.results)
    assert all(item.error_type == "ValueError" for item in result.results)
    assert run_repository.update.await_count == 2


@pytest.mark.asyncio
async def test_execute_records_error_when_retrieval_only_returns_answer_metrics(
    use_case,
    dataset_repository,
    run_repository,
    pipeline_executor,
    organization_id,
    dataset_id,
    config,
    published_dataset,
):
    dataset_repository.get_by_id.return_value = published_dataset
    pipeline_executor.execute.return_value = EvaluationPipelineResult(
        answer_metrics=AnswerMetrics(
            faithfulness=0.9,
            answer_relevancy=0.8,
            citation_accuracy=0.75,
        ),
    )

    result = await use_case.execute(
        organization_id=organization_id,
        dataset_id=dataset_id,
        mode=EvaluationRunMode.RETRIEVAL_ONLY,
        config=config,
    )

    assert result.status == EvaluationRunStatus.COMPLETED_WITH_ERRORS
    assert all(item.status == EvaluationRunCaseStatus.ERROR for item in result.results)
    assert run_repository.update.await_count == 2


@pytest.mark.asyncio
async def test_execute_marks_run_as_cancelled_when_execution_is_cancelled(
    use_case,
    dataset_repository,
    run_repository,
    pipeline_executor,
    organization_id,
    dataset_id,
    config,
    published_dataset,
):
    dataset_repository.get_by_id.return_value = published_dataset
    pipeline_executor.execute.side_effect = asyncio.CancelledError()

    run_repository.get_by_id.side_effect = lambda **_: (
        run_repository.update.await_args.args[0]
        if run_repository.update.await_count
        else run_repository.add.await_args.args[0]
    )
    with pytest.raises(asyncio.CancelledError):
        await use_case.execute(
            organization_id=organization_id,
            dataset_id=dataset_id,
            mode=EvaluationRunMode.FULL,
            config=config,
        )

    run_repository.update.assert_awaited_once()

    cancelled_run = run_repository.update.await_args.args[0]

    assert cancelled_run.status == EvaluationRunStatus.CANCELLED
    assert cancelled_run.completed_at is not None
    assert cancelled_run.summary is None
    assert cancelled_run.results == ()


@pytest.mark.asyncio
async def test_execute_preserves_results_when_cancelled(
    use_case,
    dataset_repository,
    run_repository,
    pipeline_executor,
    organization_id,
    dataset_id,
    config,
    published_dataset,
):
    run_repository.get_by_id.side_effect = lambda **_: (
        run_repository.update.await_args.args[0]
        if run_repository.update.await_count
        else run_repository.add.await_args.args[0]
    )
    dataset_repository.get_by_id.return_value = published_dataset

    pipeline_executor.execute.side_effect = [
        EvaluationPipelineResult(
            retrieval_metrics=RetrievalMetrics(
                recall=0.8,
                precision=0.6,
                mrr=0.9,
                ndcg=0.85,
            ),
            answer_metrics=AnswerMetrics(
                faithfulness=0.9,
                answer_relevancy=0.8,
                citation_accuracy=0.75,
            ),
        ),
        asyncio.CancelledError(),
    ]

    with pytest.raises(asyncio.CancelledError):
        await use_case.execute(
            organization_id=organization_id,
            dataset_id=dataset_id,
            mode=EvaluationRunMode.FULL,
            config=config,
        )

    assert run_repository.update.await_count == 2

    cancelled_run = run_repository.update.await_args_list[1].args[0]

    assert cancelled_run.status == EvaluationRunStatus.CANCELLED
    assert cancelled_run.completed_at is not None
    assert cancelled_run.summary is None
    assert len(cancelled_run.results) == 1
    assert cancelled_run.results[0].status == EvaluationRunCaseStatus.SUCCESS


@pytest.mark.asyncio
async def test_execute_persists_cancelled_status_after_repeated_cancellation(
    use_case,
    dataset_repository,
    run_repository,
    pipeline_executor,
    organization_id,
    dataset_id,
    config,
    published_dataset,
):
    run_repository.get_by_id.side_effect = lambda **_: (
        run_repository.update.await_args.args[0]
        if run_repository.update.await_count
        else run_repository.add.await_args.args[0]
    )
    dataset_repository.get_by_id.return_value = published_dataset
    pipeline_executor.execute.side_effect = asyncio.CancelledError()

    current_task = asyncio.current_task()
    assert current_task is not None

    async def cancel_during_persistence(run):
        current_task.cancel()
        await asyncio.sleep(0)

    run_repository.update.side_effect = cancel_during_persistence

    with pytest.raises(asyncio.CancelledError):
        await use_case.execute(
            organization_id=organization_id,
            dataset_id=dataset_id,
            mode=EvaluationRunMode.FULL,
            config=config,
        )

    run_repository.update.assert_awaited_once()

    cancelled_run = run_repository.update.await_args.args[0]

    assert cancelled_run.status == EvaluationRunStatus.CANCELLED
    assert cancelled_run.completed_at is not None
    assert cancelled_run.summary is None


@pytest.mark.asyncio
async def test_execute_preserves_original_error_when_recovery_lookup_fails(
    use_case,
    dataset_repository,
    run_repository,
    organization_id,
    dataset_id,
    config,
    published_dataset,
):
    dataset_repository.get_by_id.return_value = published_dataset

    original_error = RuntimeError("Original persistence failure")
    run_repository.update.side_effect = original_error
    run_repository.get_by_id.side_effect = RuntimeError("Recovery lookup failed")

    with pytest.raises(RuntimeError, match="Original persistence failure"):
        await use_case.execute(
            organization_id=organization_id,
            dataset_id=dataset_id,
            mode=EvaluationRunMode.FULL,
            config=config,
        )

    run_repository.get_by_id.assert_awaited_once()


@pytest.mark.asyncio
async def test_execute_preserves_original_error_when_recovery_rollback_fails(
    use_case,
    dataset_repository,
    uow,
    run_repository,
    organization_id,
    dataset_id,
    config,
    published_dataset,
):
    dataset_repository.get_by_id.return_value = published_dataset

    original_error = RuntimeError("Original persistence failure")
    run_repository.update.side_effect = original_error
    uow.rollback.side_effect = RuntimeError("Recovery rollback failed")

    with pytest.raises(RuntimeError, match="Original persistence failure"):
        await use_case.execute(
            organization_id=organization_id,
            dataset_id=dataset_id,
            mode=EvaluationRunMode.FULL,
            config=config,
        )

    uow.rollback.assert_awaited_once()
    run_repository.get_by_id.assert_awaited_once()


@pytest.mark.asyncio
async def test_execute_logs_error_when_terminal_status_persistence_fails(
    use_case,
    dataset_repository,
    run_repository,
    organization_id,
    dataset_id,
    config,
    published_dataset,
    caplog,
):
    caplog.set_level(
        logging.ERROR,
        logger="knowflow.application.use_cases.execute_evaluation_run",
    )
    dataset_repository.get_by_id.return_value = published_dataset

    run_repository.get_by_id.side_effect = lambda **_: (
        run_repository.add.await_args.args[0]
    )

    original_error = RuntimeError("Original persistence failure")
    run_repository.update.side_effect = [
        original_error,
        RuntimeError("Failed to persist FAILED status"),
    ]

    with pytest.raises(RuntimeError, match="Original persistence failure"):
        await use_case.execute(
            organization_id=organization_id,
            dataset_id=dataset_id,
            mode=EvaluationRunMode.FULL,
            config=config,
        )

    assert "Failed to persist evaluation run terminal status" in caplog.text
    assert "Failed to persist FAILED status" in caplog.text


@pytest.mark.asyncio
async def test_execute_raises_when_dataset_belongs_to_another_organization(
    use_case,
    dataset_repository,
    run_repository,
    organization_id,
    dataset_id,
    config,
):
    dataset_repository.get_by_id.return_value = EvaluationDataset(
        id=dataset_id,
        organization_id=uuid4(),
        name="Another organization's dataset",
    )

    with pytest.raises(
        EvaluationDatasetNotFoundError,
        match="does not belong to organization",
    ):
        await use_case.execute(
            organization_id=organization_id,
            dataset_id=dataset_id,
            mode=EvaluationRunMode.FULL,
            config=config,
        )

    run_repository.add.assert_not_awaited()
