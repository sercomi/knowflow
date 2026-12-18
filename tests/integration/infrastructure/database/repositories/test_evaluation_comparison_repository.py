from dataclasses import replace
from datetime import UTC, datetime

import pytest
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from knowflow.application.use_cases.compare_evaluation_runs import (
    CompareEvaluationRuns,
)
from knowflow.domain.entities.evaluation_comparison import EvaluationComparison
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
from knowflow.domain.value_objects.evaluation_comparison_summary import (
    EvaluationComparisonSummary,
)
from knowflow.domain.value_objects.evaluation_comparison_thresholds import (
    EvaluationComparisonThresholds,
)
from knowflow.domain.value_objects.evaluation_run_config import (
    EvaluationRunConfig,
)
from knowflow.domain.value_objects.evaluation_run_summary import (
    EvaluationRunSummary,
)
from knowflow.domain.value_objects.metric_comparison import MetricComparison
from knowflow.domain.value_objects.retrieval_metrics import RetrievalMetrics
from knowflow.infrastructure.database.repositories import (
    SqlAlchemyEvaluationComparisonRepository,
    SqlAlchemyEvaluationDatasetRepository,
    SqlAlchemyEvaluationRunRepository,
)
from knowflow.infrastructure.database.unit_of_work import (
    SqlAlchemyUnitOfWork,
)
from tests.integration.infrastructure.database.repositories.helpers import (
    create_evaluation_dataset,
)


async def create_comparison(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> EvaluationComparison:
    dataset, _ = await create_evaluation_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    dataset_repository = SqlAlchemyEvaluationDatasetRepository(session)

    await dataset_repository.add(dataset)
    await session.flush()

    published_dataset = dataset.publish_draft()

    await dataset_repository.update(published_dataset)
    await session.flush()

    version = published_dataset.versions[0]

    run_repository = SqlAlchemyEvaluationRunRepository(session)
    runs = []

    for _ in range(2):
        run = EvaluationRun(
            organization_id=published_dataset.organization_id,
            dataset_id=published_dataset.id,
            dataset_version_id=version.id,
            mode=EvaluationRunMode.RETRIEVAL_ONLY,
            config=EvaluationRunConfig({"retrieval_k": 5}),
            expected_case_ids=frozenset(case.id for case in version.cases),
            results=tuple(
                EvaluationRunCaseResult(
                    evaluation_case_id=case.id,
                    status=EvaluationRunCaseStatus.SUCCESS,
                    retrieval_metrics=RetrievalMetrics(
                        recall=0.8,
                        precision=0.7,
                        mrr=0.9,
                        ndcg=0.85,
                    ),
                )
                for case in version.cases
            ),
            status=EvaluationRunStatus.COMPLETED,
            summary=EvaluationRunSummary(
                total_cases=1,
                successful_cases=1,
                failed_cases=0,
                retrieval_case_count=1,
                answer_case_count=0,
                retrieval_metrics=RetrievalMetrics(
                    recall=0.8,
                    precision=0.7,
                    mrr=0.9,
                    ndcg=0.85,
                ),
                answer_metrics=None,
            ),
            completed_at=datetime.now(UTC),
        )

        await run_repository.add(run)
        runs.append(run)

    await session.flush()

    return EvaluationComparison(
        organization_id=published_dataset.organization_id,
        baseline_run_id=runs[0].id,
        candidate_run_id=runs[1].id,
        thresholds=EvaluationComparisonThresholds(),
        metrics={
            "recall": MetricComparison(
                baseline_value=0.7,
                candidate_value=0.9,
                difference=0.2,
                threshold=0.02,
                status=MetricComparisonStatus.IMPROVED,
            ),
            "precision": MetricComparison(
                baseline_value=0.8,
                candidate_value=0.8,
                difference=0.0,
                threshold=0.02,
                status=MetricComparisonStatus.UNCHANGED,
            ),
        },
        summary=EvaluationComparisonSummary(
            total_metrics=2,
            comparable_metrics=2,
            improved_metrics=1,
            regressed_metrics=0,
            unchanged_metrics=1,
            not_comparable_metrics=0,
            status=EvaluationComparisonStatus.IMPROVED,
        ),
    )


@pytest.mark.integration
async def test_add_and_get_by_id_comparison(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    comparison = await create_comparison(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    repository = SqlAlchemyEvaluationComparisonRepository(session)

    await repository.add(comparison)
    await session.flush()

    result = await repository.get_by_id(
        comparison_id=comparison.id,
        organization_id=comparison.organization_id,
    )

    assert result is not None
    assert result.id == comparison.id
    assert result.organization_id == comparison.organization_id
    assert result.baseline_run_id == comparison.baseline_run_id
    assert result.candidate_run_id == comparison.candidate_run_id
    assert result.thresholds == comparison.thresholds
    assert dict(result.metrics) == dict(comparison.metrics)
    assert result.summary == comparison.summary
    assert result.created_at == comparison.created_at


@pytest.mark.integration
async def test_get_by_id_does_not_expose_comparison_from_another_real_organization(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    comparison_a = await create_comparison(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )
    comparison_b = await create_comparison(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    assert comparison_a.organization_id != comparison_b.organization_id

    repository = SqlAlchemyEvaluationComparisonRepository(session)

    await repository.add(comparison_a)
    await repository.add(comparison_b)
    await session.flush()

    result_from_a = await repository.get_by_id(
        comparison_id=comparison_b.id,
        organization_id=comparison_a.organization_id,
    )
    result_from_b = await repository.get_by_id(
        comparison_id=comparison_b.id,
        organization_id=comparison_b.organization_id,
    )

    assert result_from_a is None
    assert result_from_b is not None
    assert result_from_b.id == comparison_b.id


@pytest.mark.integration
async def test_add_rejects_run_from_different_organization(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    comparison = await create_comparison(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    foreign_dataset, _ = await create_evaluation_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    dataset_repository = SqlAlchemyEvaluationDatasetRepository(session)
    await dataset_repository.add(foreign_dataset)
    await session.flush()

    published_foreign_dataset = foreign_dataset.publish_draft()
    await dataset_repository.update(published_foreign_dataset)
    await session.flush()

    foreign_version = published_foreign_dataset.versions[0]

    foreign_run = EvaluationRun(
        organization_id=published_foreign_dataset.organization_id,
        dataset_id=published_foreign_dataset.id,
        dataset_version_id=foreign_version.id,
        mode=EvaluationRunMode.RETRIEVAL_ONLY,
        config=EvaluationRunConfig({"retrieval_k": 5}),
        expected_case_ids=frozenset(case.id for case in foreign_version.cases),
    )

    run_repository = SqlAlchemyEvaluationRunRepository(session)
    await run_repository.add(foreign_run)
    await session.flush()

    invalid_comparison = replace(
        comparison,
        candidate_run_id=foreign_run.id,
    )

    repository = SqlAlchemyEvaluationComparisonRepository(session)
    await repository.add(invalid_comparison)

    with pytest.raises(IntegrityError):
        await session.flush()


@pytest.mark.integration
async def test_compare_evaluation_runs_persists_comparison(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    comparison_template = await create_comparison(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    await session.commit()

    uow = SqlAlchemyUnitOfWork(session_factory)
    use_case = CompareEvaluationRuns(uow=uow)

    comparison = await use_case.execute(
        organization_id=comparison_template.organization_id,
        baseline_run_id=comparison_template.baseline_run_id,
        candidate_run_id=comparison_template.candidate_run_id,
    )

    async with session_factory() as verification_session:
        repository = SqlAlchemyEvaluationComparisonRepository(verification_session)
        persisted = await repository.get_by_id(
            comparison_id=comparison.id,
            organization_id=comparison.organization_id,
        )

    assert persisted is not None
    assert persisted.id == comparison.id
    assert persisted.baseline_run_id == comparison.baseline_run_id
    assert persisted.candidate_run_id == comparison.candidate_run_id
    assert persisted.metrics == comparison.metrics
    assert persisted.summary == comparison.summary
