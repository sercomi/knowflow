from dataclasses import replace
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from knowflow.domain.entities.evaluation_dataset_case import (
    EvaluationDatasetCase,
)
from knowflow.domain.entities.evaluation_run import EvaluationRun
from knowflow.domain.entities.evaluation_run_case_result import (
    EvaluationRunCaseResult,
)
from knowflow.domain.enums.evaluation_run_case_status import (
    EvaluationRunCaseStatus,
)
from knowflow.domain.enums.evaluation_run_mode import EvaluationRunMode
from knowflow.domain.enums.evaluation_run_status import EvaluationRunStatus
from knowflow.domain.exceptions import EntityNotFoundError
from knowflow.domain.value_objects.answer_metrics import AnswerMetrics
from knowflow.domain.value_objects.evaluation_run_config import (
    EvaluationRunConfig,
)
from knowflow.domain.value_objects.retrieval_metrics import RetrievalMetrics
from knowflow.infrastructure.database.repositories import (
    SqlAlchemyEvaluationDatasetRepository,
    SqlAlchemyEvaluationRunRepository,
)
from tests.integration.infrastructure.database.repositories.helpers import (
    create_evaluation_dataset,
)


async def create_published_dataset(
    session: AsyncSession,
    session_factory,
    tmp_path,
    *,
    case_count: int = 1,
):
    dataset, _ = await create_evaluation_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    for index in range(1, case_count):
        dataset = dataset.add_case(
            EvaluationDatasetCase(
                organization_id=dataset.organization_id,
                query=f"Additional evaluation query {index}",
            )
        )

    repository = SqlAlchemyEvaluationDatasetRepository(session)

    await repository.add(dataset)
    await session.flush()

    published_dataset = dataset.publish_draft()

    await repository.update(published_dataset)
    await session.flush()

    return published_dataset


@pytest.mark.integration
async def test_add_and_get_by_id_running_run(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    dataset = await create_published_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    version = dataset.versions[0]

    run = EvaluationRun(
        organization_id=dataset.organization_id,
        dataset_id=dataset.id,
        dataset_version_id=version.id,
        mode=EvaluationRunMode.RETRIEVAL_ONLY,
        config=EvaluationRunConfig({"retrieval_k": 5}),
        expected_case_ids=frozenset(case.id for case in version.cases),
    )

    repository = SqlAlchemyEvaluationRunRepository(session)

    await repository.add(run)
    await session.flush()

    result = await repository.get_by_id(
        run_id=run.id,
        organization_id=run.organization_id,
    )

    assert result is not None
    assert result.id == run.id
    assert result.organization_id == run.organization_id
    assert result.dataset_id == run.dataset_id
    assert result.dataset_version_id == run.dataset_version_id
    assert result.mode == run.mode
    assert result.status == EvaluationRunStatus.RUNNING
    assert dict(result.config.snapshot) == {"retrieval_k": 5}
    assert result.expected_case_ids == run.expected_case_ids
    assert result.results == ()
    assert result.summary is None
    assert result.completed_at is None


@pytest.mark.integration
async def test_get_by_id_returns_none_for_different_organization(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    dataset = await create_published_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    version = dataset.versions[0]

    run = EvaluationRun(
        organization_id=dataset.organization_id,
        dataset_id=dataset.id,
        dataset_version_id=version.id,
        mode=EvaluationRunMode.RETRIEVAL_ONLY,
        config=EvaluationRunConfig({"retrieval_k": 5}),
        expected_case_ids=frozenset(case.id for case in version.cases),
    )

    repository = SqlAlchemyEvaluationRunRepository(session)

    await repository.add(run)
    await session.flush()

    result = await repository.get_by_id(
        run_id=run.id,
        organization_id=uuid4(),
    )

    assert result is None


@pytest.mark.integration
async def test_update_persists_completed_run(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    dataset = await create_published_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    version = dataset.versions[0]
    case_id = version.cases[0].id

    run = EvaluationRun(
        organization_id=dataset.organization_id,
        dataset_id=dataset.id,
        dataset_version_id=version.id,
        mode=EvaluationRunMode.RETRIEVAL_ONLY,
        config=EvaluationRunConfig({"retrieval_k": 5}),
        expected_case_ids=frozenset({case_id}),
    )

    repository = SqlAlchemyEvaluationRunRepository(session)

    await repository.add(run)
    await session.flush()

    completed_run = run.add_result(
        EvaluationRunCaseResult(
            evaluation_case_id=case_id,
            status=EvaluationRunCaseStatus.SUCCESS,
            retrieval_metrics=RetrievalMetrics(
                recall=1.0,
                precision=0.8,
                mrr=1.0,
                ndcg=0.9,
            ),
        )
    )

    await repository.update(completed_run)
    await session.flush()

    result = await repository.get_by_id(
        run_id=run.id,
        organization_id=run.organization_id,
    )

    assert result is not None
    assert result.status == EvaluationRunStatus.COMPLETED
    assert result.completed_at is not None
    assert len(result.results) == 1

    case_result = result.results[0]
    assert case_result.evaluation_case_id == case_id
    assert case_result.status == EvaluationRunCaseStatus.SUCCESS
    assert case_result.retrieval_metrics == RetrievalMetrics(
        recall=1.0,
        precision=0.8,
        mrr=1.0,
        ndcg=0.9,
    )

    assert result.summary is not None
    assert result.summary.total_cases == 1
    assert result.summary.successful_cases == 1
    assert result.summary.failed_cases == 0
    assert result.summary.retrieval_case_count == 1
    assert result.summary.retrieval_metrics == RetrievalMetrics(
        recall=1.0,
        precision=0.8,
        mrr=1.0,
        ndcg=0.9,
    )


@pytest.mark.integration
async def test_update_persists_run_with_case_errors(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    dataset = await create_published_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
        case_count=2,
    )

    version = dataset.versions[0]
    case_ids = frozenset(case.id for case in version.cases)

    run = EvaluationRun(
        organization_id=dataset.organization_id,
        dataset_id=dataset.id,
        dataset_version_id=version.id,
        mode=EvaluationRunMode.RETRIEVAL_ONLY,
        config=EvaluationRunConfig({"retrieval_k": 5}),
        expected_case_ids=case_ids,
    )

    repository = SqlAlchemyEvaluationRunRepository(session)

    await repository.add(run)
    await session.flush()

    successful_run = run.add_result(
        EvaluationRunCaseResult(
            evaluation_case_id=version.cases[0].id,
            status=EvaluationRunCaseStatus.SUCCESS,
            retrieval_metrics=RetrievalMetrics(
                recall=1.0,
                precision=0.8,
                mrr=1.0,
                ndcg=0.9,
            ),
        )
    )

    completed_run = successful_run.add_result(
        EvaluationRunCaseResult(
            evaluation_case_id=version.cases[1].id,
            status=EvaluationRunCaseStatus.ERROR,
            error_type="RetrievalError",
        )
    )

    await repository.update(completed_run)
    await session.flush()

    result = await repository.get_by_id(
        run_id=run.id,
        organization_id=run.organization_id,
    )

    assert result is not None
    assert result.status == EvaluationRunStatus.COMPLETED_WITH_ERRORS
    assert result.completed_at is not None
    assert len(result.results) == 2

    results_by_case = {item.evaluation_case_id: item for item in result.results}

    successful_result = results_by_case[version.cases[0].id]
    assert successful_result.status == EvaluationRunCaseStatus.SUCCESS
    assert successful_result.retrieval_metrics == RetrievalMetrics(
        recall=1.0,
        precision=0.8,
        mrr=1.0,
        ndcg=0.9,
    )

    failed_result = results_by_case[version.cases[1].id]
    assert failed_result.status == EvaluationRunCaseStatus.ERROR
    assert failed_result.error_type == "RetrievalError"
    assert failed_result.retrieval_metrics is None

    assert result.summary is not None
    assert result.summary.total_cases == 2
    assert result.summary.successful_cases == 1
    assert result.summary.failed_cases == 1
    assert result.summary.retrieval_case_count == 1
    assert result.summary.retrieval_metrics == RetrievalMetrics(
        recall=1.0,
        precision=0.8,
        mrr=1.0,
        ndcg=0.9,
    )


@pytest.mark.integration
async def test_update_rejects_modifying_existing_result(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    dataset = await create_published_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    version = dataset.versions[0]
    case_id = version.cases[0].id

    run = EvaluationRun(
        organization_id=dataset.organization_id,
        dataset_id=dataset.id,
        dataset_version_id=version.id,
        mode=EvaluationRunMode.RETRIEVAL_ONLY,
        config=EvaluationRunConfig({"retrieval_k": 5}),
        expected_case_ids=frozenset({case_id}),
    )

    repository = SqlAlchemyEvaluationRunRepository(session)

    await repository.add(run)
    await session.flush()

    first_result = EvaluationRunCaseResult(
        evaluation_case_id=case_id,
        status=EvaluationRunCaseStatus.SUCCESS,
        retrieval_metrics=RetrievalMetrics(
            recall=1.0,
            precision=0.8,
            mrr=1.0,
            ndcg=0.9,
        ),
    )

    updated_run = run.add_result(first_result)
    await repository.update(updated_run)
    await session.flush()

    modified_result = EvaluationRunCaseResult(
        evaluation_case_id=case_id,
        status=EvaluationRunCaseStatus.SUCCESS,
        retrieval_metrics=RetrievalMetrics(
            recall=0.5,
            precision=0.4,
            mrr=0.5,
            ndcg=0.6,
        ),
    )

    modified_run = run.add_result(modified_result)

    with pytest.raises(
        ValueError,
        match="Existing evaluation results cannot be modified",
    ):
        await repository.update(modified_run)


@pytest.mark.integration
async def test_update_raises_when_run_does_not_exist(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    dataset = await create_published_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    version = dataset.versions[0]

    run = EvaluationRun(
        organization_id=dataset.organization_id,
        dataset_id=dataset.id,
        dataset_version_id=version.id,
        mode=EvaluationRunMode.RETRIEVAL_ONLY,
        config=EvaluationRunConfig({"retrieval_k": 5}),
        expected_case_ids=frozenset(case.id for case in version.cases),
    )

    repository = SqlAlchemyEvaluationRunRepository(session)

    with pytest.raises(EntityNotFoundError):
        await repository.update(run)


@pytest.mark.integration
async def test_update_rejects_modifying_finalized_run(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    dataset = await create_published_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    version = dataset.versions[0]
    case_id = version.cases[0].id

    run = EvaluationRun(
        organization_id=dataset.organization_id,
        dataset_id=dataset.id,
        dataset_version_id=version.id,
        mode=EvaluationRunMode.RETRIEVAL_ONLY,
        config=EvaluationRunConfig({"retrieval_k": 5}),
        expected_case_ids=frozenset({case_id}),
    )

    repository = SqlAlchemyEvaluationRunRepository(session)

    await repository.add(run)
    await session.flush()

    completed_run = run.add_result(
        EvaluationRunCaseResult(
            evaluation_case_id=case_id,
            status=EvaluationRunCaseStatus.SUCCESS,
            retrieval_metrics=RetrievalMetrics(
                recall=1.0,
                precision=0.8,
                mrr=1.0,
                ndcg=0.9,
            ),
        )
    )

    await repository.update(completed_run)
    await session.flush()

    with pytest.raises(
        ValueError,
        match="Finalized evaluation runs cannot be modified",
    ):
        await repository.update(completed_run)


@pytest.mark.integration
async def test_update_rejects_modifying_run_config(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    dataset = await create_published_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    version = dataset.versions[0]

    run = EvaluationRun(
        organization_id=dataset.organization_id,
        dataset_id=dataset.id,
        dataset_version_id=version.id,
        mode=EvaluationRunMode.RETRIEVAL_ONLY,
        config=EvaluationRunConfig({"retrieval_k": 5}),
        expected_case_ids=frozenset(case.id for case in version.cases),
    )

    repository = SqlAlchemyEvaluationRunRepository(session)

    await repository.add(run)
    await session.flush()

    modified_run = replace(
        run,
        config=EvaluationRunConfig({"retrieval_k": 10}),
    )

    with pytest.raises(
        ValueError,
        match="Evaluation run metadata cannot be modified",
    ):
        await repository.update(modified_run)


@pytest.mark.integration
async def test_update_rejects_modifying_expected_cases(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    dataset = await create_published_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
        case_count=2,
    )

    version = dataset.versions[0]
    case_ids = frozenset(case.id for case in version.cases)

    run = EvaluationRun(
        organization_id=dataset.organization_id,
        dataset_id=dataset.id,
        dataset_version_id=version.id,
        mode=EvaluationRunMode.RETRIEVAL_ONLY,
        config=EvaluationRunConfig({"retrieval_k": 5}),
        expected_case_ids=case_ids,
    )

    repository = SqlAlchemyEvaluationRunRepository(session)

    await repository.add(run)
    await session.flush()

    modified_run = replace(
        run,
        expected_case_ids=frozenset({next(iter(case_ids))}),
    )

    with pytest.raises(
        ValueError,
        match="Expected evaluation cases cannot be modified",
    ):
        await repository.update(modified_run)


@pytest.mark.integration
async def test_update_persists_answer_metrics(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    dataset = await create_published_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    version = dataset.versions[0]
    case_id = version.cases[0].id

    run = EvaluationRun(
        organization_id=dataset.organization_id,
        dataset_id=dataset.id,
        dataset_version_id=version.id,
        mode=EvaluationRunMode.ANSWER_ONLY,
        config=EvaluationRunConfig({"evaluation_model": "gpt-4.1-mini"}),
        expected_case_ids=frozenset({case_id}),
    )

    repository = SqlAlchemyEvaluationRunRepository(session)

    await repository.add(run)
    await session.flush()

    answer_metrics = AnswerMetrics(
        faithfulness=0.9,
        answer_relevancy=0.8,
        citation_accuracy=1.0,
    )

    completed_run = run.add_result(
        EvaluationRunCaseResult(
            evaluation_case_id=case_id,
            status=EvaluationRunCaseStatus.SUCCESS,
            answer_metrics=answer_metrics,
        )
    )

    await repository.update(completed_run)
    await session.flush()

    result = await repository.get_by_id(
        run_id=run.id,
        organization_id=run.organization_id,
    )

    assert result is not None
    assert result.status == EvaluationRunStatus.COMPLETED
    assert len(result.results) == 1

    case_result = result.results[0]
    assert case_result.answer_metrics == answer_metrics
    assert case_result.retrieval_metrics is None

    assert result.summary is not None
    assert result.summary.answer_case_count == 1
    assert result.summary.answer_metrics == answer_metrics
    assert result.summary.retrieval_case_count == 0
    assert result.summary.retrieval_metrics is None


@pytest.mark.integration
async def test_get_by_id_does_not_expose_run_from_another_real_organization(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    dataset_a = await create_published_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    dataset_b = await create_published_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    assert dataset_a.organization_id != dataset_b.organization_id

    version_b = dataset_b.versions[0]

    run_b = EvaluationRun(
        organization_id=dataset_b.organization_id,
        dataset_id=dataset_b.id,
        dataset_version_id=version_b.id,
        mode=EvaluationRunMode.RETRIEVAL_ONLY,
        config=EvaluationRunConfig({"retrieval_k": 5}),
        expected_case_ids=frozenset(case.id for case in version_b.cases),
    )

    repository = SqlAlchemyEvaluationRunRepository(session)

    await repository.add(run_b)
    await session.flush()

    result = await repository.get_by_id(
        run_id=run_b.id,
        organization_id=dataset_a.organization_id,
    )

    assert result is None

    own_result = await repository.get_by_id(
        run_id=run_b.id,
        organization_id=dataset_b.organization_id,
    )

    assert own_result is not None
    assert own_result.id == run_b.id
    assert own_result.organization_id == dataset_b.organization_id


@pytest.mark.integration
async def test_update_persists_cancelled_run_with_partial_results(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    dataset = await create_published_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
        case_count=2,
    )

    version = dataset.versions[0]
    case_id = version.cases[0].id

    run = EvaluationRun(
        organization_id=dataset.organization_id,
        dataset_id=dataset.id,
        dataset_version_id=version.id,
        mode=EvaluationRunMode.RETRIEVAL_ONLY,
        config=EvaluationRunConfig({"retrieval_k": 5}),
        expected_case_ids=frozenset(case.id for case in version.cases),
    )

    repository = SqlAlchemyEvaluationRunRepository(session)

    await repository.add(run)
    await session.flush()

    run_with_result = run.add_result(
        EvaluationRunCaseResult(
            evaluation_case_id=case_id,
            status=EvaluationRunCaseStatus.SUCCESS,
            retrieval_metrics=RetrievalMetrics(
                recall=1.0,
                precision=0.8,
                mrr=1.0,
                ndcg=0.9,
            ),
        )
    )

    await repository.update(run_with_result)
    await session.flush()

    cancelled_run = run_with_result.cancel()

    await repository.update(cancelled_run)
    await session.flush()

    result = await repository.get_by_id(
        run_id=run.id,
        organization_id=run.organization_id,
    )

    assert result is not None
    assert result.status == EvaluationRunStatus.CANCELLED
    assert result.completed_at is not None
    assert result.summary is None
    assert len(result.results) == 1

    case_result = result.results[0]
    assert case_result.evaluation_case_id == case_id
    assert case_result.status == EvaluationRunCaseStatus.SUCCESS
    assert case_result.retrieval_metrics == RetrievalMetrics(
        recall=1.0,
        precision=0.8,
        mrr=1.0,
        ndcg=0.9,
    )


@pytest.mark.integration
async def test_update_rejects_removing_existing_results(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    dataset = await create_published_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
        case_count=2,
    )

    version = dataset.versions[0]
    case_ids = frozenset(case.id for case in version.cases)

    run = EvaluationRun(
        organization_id=dataset.organization_id,
        dataset_id=dataset.id,
        dataset_version_id=version.id,
        mode=EvaluationRunMode.RETRIEVAL_ONLY,
        config=EvaluationRunConfig({"retrieval_k": 5}),
        expected_case_ids=case_ids,
    )

    repository = SqlAlchemyEvaluationRunRepository(session)

    await repository.add(run)
    await session.flush()

    result = EvaluationRunCaseResult(
        evaluation_case_id=version.cases[0].id,
        status=EvaluationRunCaseStatus.SUCCESS,
        retrieval_metrics=RetrievalMetrics(
            recall=1.0,
            precision=0.8,
            mrr=1.0,
            ndcg=0.9,
        ),
    )

    updated_run = run.add_result(result)
    await repository.update(updated_run)
    await session.flush()

    run_without_result = replace(run, results=())

    with pytest.raises(
        ValueError,
        match="Existing evaluation results cannot be removed",
    ):
        await repository.update(run_without_result)


@pytest.mark.integration
async def test_update_rejects_unexpected_case_results(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    dataset = await create_published_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    version = dataset.versions[0]

    run = EvaluationRun(
        organization_id=dataset.organization_id,
        dataset_id=dataset.id,
        dataset_version_id=version.id,
        mode=EvaluationRunMode.RETRIEVAL_ONLY,
        config=EvaluationRunConfig({"retrieval_k": 5}),
        expected_case_ids=frozenset({version.cases[0].id}),
    )

    repository = SqlAlchemyEvaluationRunRepository(session)

    await repository.add(run)
    await session.flush()

    invalid_result = EvaluationRunCaseResult(
        evaluation_case_id=uuid4(),
        status=EvaluationRunCaseStatus.ERROR,
        error_type="RetrievalError",
    )

    invalid_run = replace(run)

    object.__setattr__(invalid_run, "results", (invalid_result,))

    with pytest.raises(
        ValueError,
        match="Evaluation results contain unexpected cases",
    ):
        await repository.update(invalid_run)
