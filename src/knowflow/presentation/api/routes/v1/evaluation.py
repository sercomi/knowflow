from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status

from knowflow.application.exceptions.evaluation_dataset_not_found_error import (
    EvaluationDatasetNotFoundError,
)
from knowflow.application.exceptions.evaluation_run_not_found_error import (
    EvaluationRunNotFoundError,
)
from knowflow.application.use_cases.compare_evaluation_runs import (
    CompareEvaluationRuns,
)
from knowflow.application.use_cases.execute_evaluation_run import (
    ExecuteEvaluationRun,
)
from knowflow.application.use_cases.get_evaluation_comparison import (
    GetEvaluationComparison,
)
from knowflow.application.use_cases.get_evaluation_run import GetEvaluationRun
from knowflow.application.use_cases.organizations import (
    ensure_organization_membership,
)
from knowflow.domain.exceptions import EntityNotFoundError
from knowflow.domain.value_objects.evaluation_comparison_thresholds import (
    EvaluationComparisonThresholds,
)
from knowflow.domain.value_objects.evaluation_run_config import (
    EvaluationRunConfig,
)
from knowflow.presentation.api.dependencies.evaluation import (
    get_compare_evaluation_runs,
    get_execute_evaluation_run,
)
from knowflow.presentation.api.dependencies.evaluation import (
    get_evaluation_comparison as get_evaluation_comparison_dependency,
)
from knowflow.presentation.api.dependencies.evaluation import (
    get_evaluation_run as get_evaluation_run_dependency,
)
from knowflow.presentation.api.dependencies.rag import (
    get_ensure_organization_membership,
)
from knowflow.presentation.api.mappers.evaluation import (
    map_evaluation_comparison,
    map_evaluation_run,
)
from knowflow.presentation.api.schemas.v1.evaluation import (
    CreateEvaluationComparisonRequest,
    CreateEvaluationRunRequest,
    EvaluationComparisonResponse,
    EvaluationRunResponse,
)
from knowflow.presentation.dependencies.auth import (
    get_active_current_user_id,
)

router = APIRouter(
    prefix="/api/v1/organizations/{organization_id}",
    tags=["evaluation"],
)


@router.get(
    "/evaluation-runs/{run_id}",
    response_model=EvaluationRunResponse,
    status_code=status.HTTP_200_OK,
)
async def get_evaluation_run(
    organization_id: UUID,
    run_id: UUID,
    requester_id: Annotated[UUID, Depends(get_active_current_user_id)],
    authorization_use_case: Annotated[
        ensure_organization_membership.EnsureOrganizationMembership,
        Depends(get_ensure_organization_membership),
    ],
    use_case: Annotated[
        GetEvaluationRun,
        Depends(get_evaluation_run_dependency),
    ],
) -> EvaluationRunResponse:
    try:
        await authorization_use_case.execute(
            organization_id=organization_id,
            requester_id=requester_id,
        )
    except EntityNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Organization or membership not found",
        ) from exc

    run = await use_case.execute(
        organization_id=organization_id,
        run_id=run_id,
    )

    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Evaluation run not found",
        )

    return map_evaluation_run(run)


@router.post(
    "/evaluation-runs",
    response_model=EvaluationRunResponse,
    status_code=status.HTTP_201_CREATED,
)
async def execute_evaluation_run(
    organization_id: UUID,
    payload: CreateEvaluationRunRequest,
    requester_id: Annotated[UUID, Depends(get_active_current_user_id)],
    authorization_use_case: Annotated[
        ensure_organization_membership.EnsureOrganizationMembership,
        Depends(get_ensure_organization_membership),
    ],
    use_case: Annotated[
        ExecuteEvaluationRun,
        Depends(get_execute_evaluation_run),
    ],
) -> EvaluationRunResponse:
    try:
        await authorization_use_case.execute(
            organization_id=organization_id,
            requester_id=requester_id,
        )
    except EntityNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Organization or membership not found",
        ) from exc

    try:
        run = await use_case.execute(
            organization_id=organization_id,
            dataset_id=payload.dataset_id,
            mode=payload.mode,
            config=EvaluationRunConfig(
                snapshot=payload.config.model_dump(mode="json"),
            ),
        )
    except EvaluationDatasetNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    return map_evaluation_run(run)


@router.post(
    "/evaluation-comparisons",
    response_model=EvaluationComparisonResponse,
    status_code=status.HTTP_201_CREATED,
)
async def compare_evaluation_runs(
    organization_id: UUID,
    payload: CreateEvaluationComparisonRequest,
    requester_id: Annotated[UUID, Depends(get_active_current_user_id)],
    authorization_use_case: Annotated[
        ensure_organization_membership.EnsureOrganizationMembership,
        Depends(get_ensure_organization_membership),
    ],
    use_case: Annotated[
        CompareEvaluationRuns,
        Depends(get_compare_evaluation_runs),
    ],
) -> EvaluationComparisonResponse:
    try:
        await authorization_use_case.execute(
            organization_id=organization_id,
            requester_id=requester_id,
        )
    except EntityNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Organization or membership not found",
        ) from exc

    try:
        comparison = await use_case.execute(
            organization_id=organization_id,
            baseline_run_id=payload.baseline_run_id,
            candidate_run_id=payload.candidate_run_id,
            thresholds=EvaluationComparisonThresholds(
                recall=payload.thresholds.recall,
                precision=payload.thresholds.precision,
                mrr=payload.thresholds.mrr,
                ndcg=payload.thresholds.ndcg,
                faithfulness=payload.thresholds.faithfulness,
                answer_relevancy=payload.thresholds.answer_relevancy,
                citation_accuracy=payload.thresholds.citation_accuracy,
            ),
        )
    except EvaluationRunNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    return map_evaluation_comparison(comparison)


@router.get(
    "/evaluation-comparisons/{comparison_id}",
    response_model=EvaluationComparisonResponse,
    status_code=status.HTTP_200_OK,
)
async def get_evaluation_comparison(
    organization_id: UUID,
    comparison_id: UUID,
    requester_id: Annotated[UUID, Depends(get_active_current_user_id)],
    authorization_use_case: Annotated[
        ensure_organization_membership.EnsureOrganizationMembership,
        Depends(get_ensure_organization_membership),
    ],
    use_case: Annotated[
        GetEvaluationComparison,
        Depends(get_evaluation_comparison_dependency),
    ],
) -> EvaluationComparisonResponse:
    try:
        await authorization_use_case.execute(
            organization_id=organization_id,
            requester_id=requester_id,
        )
    except EntityNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Organization or membership not found",
        ) from exc

    comparison = await use_case.execute(
        organization_id=organization_id,
        comparison_id=comparison_id,
    )

    if comparison is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Evaluation comparison not found",
        )

    return map_evaluation_comparison(comparison)
