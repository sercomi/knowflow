from datetime import UTC, datetime
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx2
import pytest
from fastapi import FastAPI

from knowflow.application.exceptions.evaluation_dataset_not_found_error import (
    EvaluationDatasetNotFoundError,
)
from knowflow.application.exceptions.evaluation_run_not_found_error import (
    EvaluationRunNotFoundError,
)
from knowflow.domain.enums.evaluation_comparison_status import (
    EvaluationComparisonStatus,
)
from knowflow.domain.enums.evaluation_run_mode import EvaluationRunMode
from knowflow.domain.enums.evaluation_run_status import EvaluationRunStatus
from knowflow.domain.value_objects.evaluation_comparison_thresholds import (
    EvaluationComparisonThresholds,
)
from knowflow.presentation.api.dependencies.evaluation import (
    get_compare_evaluation_runs,
    get_evaluation_run,
    get_execute_evaluation_run,
)
from knowflow.presentation.api.routes.v1.evaluation import (
    get_evaluation_comparison_dependency,
)
from knowflow.presentation.api.schemas.v1.evaluation import (
    EvaluationComparisonResponse,
    EvaluationComparisonSummaryResponse,
    EvaluationComparisonThresholdsRequest,
    EvaluationRunResponse,
)
from tests.conftest import AuthenticatedOrganization


@pytest.mark.asyncio
async def test_evaluation_run_returns_created_run(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = authenticated_organization

    run_response = EvaluationRunResponse(
        id=uuid4(),
        organization_id=context.organization_id,
        dataset_id=uuid4(),
        dataset_version_id=uuid4(),
        mode=EvaluationRunMode.FULL,
        status=EvaluationRunStatus.COMPLETED,
        config={
            "retrieval": {"top_k": 5},
            "generation": {
                "model": "gpt-4.1-mini",
                "model_context_window": 128000,
                "max_context_tokens": 8000,
                "max_output_tokens": 2000,
                "temperature": 0.0,
            },
        },
        results=[],
        summary=None,
        created_at=datetime.now(UTC),
        completed_at=datetime.now(UTC),
    )

    use_case = AsyncMock()
    use_case.execute.return_value = object()

    app.dependency_overrides[get_execute_evaluation_run] = lambda: use_case

    monkeypatch.setattr(
        "knowflow.presentation.api.routes.v1.evaluation.map_evaluation_run",
        lambda _: run_response,
    )

    response = await client.post(
        f"/api/v1/organizations/{context.organization_id}/evaluation-runs",
        headers={"Authorization": f"Bearer {context.access_token}"},
        json={
            "dataset_id": str(uuid4()),
            "mode": "full",
            "config": {
                "retrieval": {"top_k": 5},
                "generation": {
                    "model": "gpt-4.1-mini",
                    "model_context_window": 128000,
                    "max_context_tokens": 8000,
                    "max_output_tokens": 2000,
                    "temperature": 0.0,
                },
            },
        },
    )

    assert response.status_code == 201
    assert response.json()["id"] == str(run_response.id)
    assert response.json()["status"] == "completed"

    use_case.execute.assert_awaited_once()
    call_kwargs = use_case.execute.await_args.kwargs

    assert call_kwargs["organization_id"] == context.organization_id
    assert call_kwargs["mode"] == EvaluationRunMode.FULL


@pytest.mark.asyncio
async def test_evaluation_run_rejects_non_member(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
) -> None:
    context = authenticated_organization
    email = f"{uuid4().hex}@example.com"
    password = "SecurePassword123!"

    register_response = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password},
    )
    assert register_response.status_code == 201

    login_response = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    assert login_response.status_code == 200

    use_case = AsyncMock()
    app.dependency_overrides[get_execute_evaluation_run] = lambda: use_case

    response = await client.post(
        f"/api/v1/organizations/{context.organization_id}/evaluation-runs",
        headers={
            "Authorization": f"Bearer {login_response.json()['access_token']}",
        },
        json={
            "dataset_id": str(uuid4()),
            "mode": "full",
            "config": {
                "retrieval": {"top_k": 5},
                "generation": {
                    "model": "gpt-4.1-mini",
                    "model_context_window": 128000,
                    "max_context_tokens": 8000,
                    "max_output_tokens": 2000,
                    "temperature": 0.0,
                },
            },
        },
    )

    assert response.status_code == 404
    assert response.json() == {
        "detail": "Organization or membership not found",
    }

    use_case.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_evaluation_run_returns_404_when_dataset_does_not_exist(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
) -> None:
    context = authenticated_organization

    use_case = AsyncMock()
    use_case.execute.side_effect = EvaluationDatasetNotFoundError(
        "Evaluation dataset not found"
    )
    app.dependency_overrides[get_execute_evaluation_run] = lambda: use_case

    response = await client.post(
        f"/api/v1/organizations/{context.organization_id}/evaluation-runs",
        headers={"Authorization": f"Bearer {context.access_token}"},
        json={
            "dataset_id": str(uuid4()),
            "mode": "full",
            "config": {
                "retrieval": {"top_k": 5},
                "generation": {
                    "model": "gpt-4.1-mini",
                    "model_context_window": 128000,
                    "max_context_tokens": 8000,
                    "max_output_tokens": 2000,
                    "temperature": 0.0,
                },
            },
        },
    )

    assert response.status_code == 404
    assert response.json() == {
        "detail": "Evaluation dataset not found",
    }

    use_case.execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_evaluation_run_returns_422_when_dataset_has_no_published_version(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
) -> None:
    context = authenticated_organization

    use_case = AsyncMock()
    use_case.execute.side_effect = ValueError(
        "Evaluation dataset has no published version"
    )
    app.dependency_overrides[get_execute_evaluation_run] = lambda: use_case

    response = await client.post(
        f"/api/v1/organizations/{context.organization_id}/evaluation-runs",
        headers={"Authorization": f"Bearer {context.access_token}"},
        json={
            "dataset_id": str(uuid4()),
            "mode": "full",
            "config": {
                "retrieval": {"top_k": 5},
                "generation": {
                    "model": "gpt-4.1-mini",
                    "model_context_window": 128000,
                    "max_context_tokens": 8000,
                    "max_output_tokens": 2000,
                    "temperature": 0.0,
                },
            },
        },
    )

    assert response.status_code == 422
    assert response.json() == {
        "detail": "Evaluation dataset has no published version",
    }

    use_case.execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_evaluation_run_returns_422_when_published_version_has_no_cases(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
) -> None:
    context = authenticated_organization

    use_case = AsyncMock()
    use_case.execute.side_effect = ValueError(
        "Published evaluation dataset version has no cases"
    )
    app.dependency_overrides[get_execute_evaluation_run] = lambda: use_case

    response = await client.post(
        f"/api/v1/organizations/{context.organization_id}/evaluation-runs",
        headers={"Authorization": f"Bearer {context.access_token}"},
        json={
            "dataset_id": str(uuid4()),
            "mode": "full",
            "config": {
                "retrieval": {"top_k": 5},
                "generation": {
                    "model": "gpt-4.1-mini",
                    "model_context_window": 128000,
                    "max_context_tokens": 8000,
                    "max_output_tokens": 2000,
                    "temperature": 0.0,
                },
            },
        },
    )

    assert response.status_code == 422
    assert response.json() == {
        "detail": "Published evaluation dataset version has no cases",
    }

    use_case.execute.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("config", "expected_status"),
    [
        (
            {
                "retrieval": {"top_k": 0},
                "generation": {
                    "model": "gpt-4.1-mini",
                    "model_context_window": 128000,
                    "max_context_tokens": 8000,
                    "max_output_tokens": 2000,
                    "temperature": 0.0,
                },
            },
            422,
        ),
        (
            {
                "retrieval": {"top_k": 5},
                "generation": {
                    "model": "gpt-4.1-mini",
                    "model_context_window": 128000,
                    "max_context_tokens": 8000,
                    "max_output_tokens": 2000,
                    "temperature": 3.0,
                },
            },
            422,
        ),
        (
            {
                "retrieval": {"top_k": 5, "unexpected": True},
                "generation": {
                    "model": "gpt-4.1-mini",
                    "model_context_window": 128000,
                    "max_context_tokens": 8000,
                    "max_output_tokens": 2000,
                    "temperature": 0.0,
                },
            },
            422,
        ),
    ],
)
async def test_evaluation_run_rejects_invalid_config(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
    config: dict[str, object],
    expected_status: int,
) -> None:
    context = authenticated_organization
    use_case = AsyncMock()
    app.dependency_overrides[get_execute_evaluation_run] = lambda: use_case

    response = await client.post(
        f"/api/v1/organizations/{context.organization_id}/evaluation-runs",
        headers={"Authorization": f"Bearer {context.access_token}"},
        json={
            "dataset_id": str(uuid4()),
            "mode": "full",
            "config": config,
        },
    )

    assert response.status_code == expected_status
    use_case.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_evaluation_run_returns_503_when_openai_is_not_configured(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
) -> None:
    context = authenticated_organization
    app.state.openai_client = None

    response = await client.post(
        f"/api/v1/organizations/{context.organization_id}/evaluation-runs",
        headers={"Authorization": f"Bearer {context.access_token}"},
        json={
            "dataset_id": str(uuid4()),
            "mode": "full",
            "config": {
                "retrieval": {"top_k": 5},
                "generation": {
                    "model": "gpt-4.1-mini",
                    "model_context_window": 128000,
                    "max_context_tokens": 8000,
                    "max_output_tokens": 2000,
                    "temperature": 0.0,
                },
            },
        },
    )

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Evaluation service is not configured",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("run_status", "expected_status"),
    [
        (EvaluationRunStatus.COMPLETED, "completed"),
        (EvaluationRunStatus.CANCELLED, "cancelled"),
    ],
)
async def test_get_evaluation_run_returns_run(
    run_status: EvaluationRunStatus,
    expected_status: str,
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = authenticated_organization

    run_response = EvaluationRunResponse(
        id=uuid4(),
        organization_id=context.organization_id,
        dataset_id=uuid4(),
        dataset_version_id=uuid4(),
        mode=EvaluationRunMode.FULL,
        status=run_status,
        config={
            "retrieval": {"top_k": 5},
            "generation": {
                "model": "gpt-4.1-mini",
                "model_context_window": 128000,
                "max_context_tokens": 8000,
                "max_output_tokens": 2000,
                "temperature": 0.0,
            },
        },
        results=[],
        summary=None,
        created_at=datetime.now(UTC),
        completed_at=datetime.now(UTC),
    )

    use_case = AsyncMock()
    use_case.execute.return_value = object()

    app.dependency_overrides[get_evaluation_run] = lambda: use_case

    monkeypatch.setattr(
        "knowflow.presentation.api.routes.v1.evaluation.map_evaluation_run",
        lambda _: run_response,
    )

    response = await client.get(
        (
            f"/api/v1/organizations/{context.organization_id}"
            f"/evaluation-runs/{run_response.id}"
        ),
        headers={"Authorization": f"Bearer {context.access_token}"},
    )

    assert response.status_code == 200
    assert response.json()["id"] == str(run_response.id)
    assert response.json()["status"] == expected_status

    use_case.execute.assert_awaited_once_with(
        organization_id=context.organization_id,
        run_id=run_response.id,
    )


@pytest.mark.asyncio
async def test_get_evaluation_run_returns_404_when_run_does_not_exist(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
) -> None:
    context = authenticated_organization

    use_case = AsyncMock()
    use_case.execute.return_value = None

    app.dependency_overrides[get_evaluation_run] = lambda: use_case

    run_id = uuid4()

    response = await client.get(
        (f"/api/v1/organizations/{context.organization_id}/evaluation-runs/{run_id}"),
        headers={"Authorization": f"Bearer {context.access_token}"},
    )

    assert response.status_code == 404
    assert response.json() == {
        "detail": "Evaluation run not found",
    }

    use_case.execute.assert_awaited_once_with(
        organization_id=context.organization_id,
        run_id=run_id,
    )


@pytest.mark.asyncio
async def test_get_evaluation_run_returns_404_when_scoped_run_is_not_found(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
) -> None:
    context = authenticated_organization

    use_case = AsyncMock()
    use_case.execute.return_value = None

    app.dependency_overrides[get_evaluation_run] = lambda: use_case

    run_id = uuid4()

    response = await client.get(
        (f"/api/v1/organizations/{context.organization_id}/evaluation-runs/{run_id}"),
        headers={"Authorization": f"Bearer {context.access_token}"},
    )

    assert response.status_code == 404
    assert response.json() == {
        "detail": "Evaluation run not found",
    }

    use_case.execute.assert_awaited_once_with(
        organization_id=context.organization_id,
        run_id=run_id,
    )


@pytest.mark.asyncio
async def test_create_evaluation_comparison_returns_201(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = authenticated_organization

    comparison_response = EvaluationComparisonResponse(
        id=uuid4(),
        organization_id=context.organization_id,
        baseline_run_id=uuid4(),
        candidate_run_id=uuid4(),
        thresholds=EvaluationComparisonThresholdsRequest(),
        metrics={},
        summary=EvaluationComparisonSummaryResponse(
            total_metrics=0,
            comparable_metrics=0,
            not_comparable_metrics=0,
            regressions=0,
            improvements=0,
            unchanged=0,
            status=EvaluationComparisonStatus.UNCHANGED,
        ),
        created_at=datetime.now(UTC),
    )

    use_case = AsyncMock()
    use_case.execute.return_value = object()

    app.dependency_overrides[get_compare_evaluation_runs] = lambda: use_case

    monkeypatch.setattr(
        "knowflow.presentation.api.routes.v1.evaluation.map_evaluation_comparison",
        lambda _: comparison_response,
    )

    payload = {
        "baseline_run_id": str(comparison_response.baseline_run_id),
        "candidate_run_id": str(comparison_response.candidate_run_id),
    }

    response = await client.post(
        (f"/api/v1/organizations/{context.organization_id}/evaluation-comparisons"),
        json=payload,
        headers={"Authorization": f"Bearer {context.access_token}"},
    )

    assert response.status_code == 201
    assert response.json()["id"] == str(comparison_response.id)

    use_case.execute.assert_awaited_once_with(
        organization_id=context.organization_id,
        baseline_run_id=comparison_response.baseline_run_id,
        candidate_run_id=comparison_response.candidate_run_id,
        thresholds=EvaluationComparisonThresholds(
            recall=0.02,
            precision=0.02,
            mrr=0.02,
            ndcg=0.02,
            faithfulness=0.05,
            answer_relevancy=0.05,
            citation_accuracy=0.02,
        ),
    )


@pytest.mark.asyncio
async def test_create_evaluation_comparison_returns_404_when_runs_do_not_exist(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
) -> None:
    context = authenticated_organization

    use_case = AsyncMock()
    use_case.execute.side_effect = EvaluationRunNotFoundError(
        "Evaluation run not found"
    )

    app.dependency_overrides[get_compare_evaluation_runs] = lambda: use_case

    baseline_run_id = uuid4()
    candidate_run_id = uuid4()

    response = await client.post(
        (f"/api/v1/organizations/{context.organization_id}/evaluation-comparisons"),
        json={
            "baseline_run_id": str(baseline_run_id),
            "candidate_run_id": str(candidate_run_id),
        },
        headers={"Authorization": f"Bearer {context.access_token}"},
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "Evaluation run not found"}

    use_case.execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_create_evaluation_comparison_returns_422_when_runs_are_incompatible(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
) -> None:
    context = authenticated_organization

    use_case = AsyncMock()
    use_case.execute.side_effect = ValueError(
        "Evaluation runs belong to different datasets"
    )

    app.dependency_overrides[get_compare_evaluation_runs] = lambda: use_case

    response = await client.post(
        (f"/api/v1/organizations/{context.organization_id}/evaluation-comparisons"),
        json={
            "baseline_run_id": str(uuid4()),
            "candidate_run_id": str(uuid4()),
        },
        headers={"Authorization": f"Bearer {context.access_token}"},
    )

    assert response.status_code == 422
    assert response.json() == {"detail": "Evaluation runs belong to different datasets"}


@pytest.mark.asyncio
async def test_create_evaluation_comparison_rejects_negative_threshold(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
) -> None:
    context = authenticated_organization

    use_case = AsyncMock()
    app.dependency_overrides[get_compare_evaluation_runs] = lambda: use_case

    response = await client.post(
        (f"/api/v1/organizations/{context.organization_id}/evaluation-comparisons"),
        json={
            "baseline_run_id": str(uuid4()),
            "candidate_run_id": str(uuid4()),
            "thresholds": {"recall": -0.1},
        },
        headers={"Authorization": f"Bearer {context.access_token}"},
    )

    assert response.status_code == 422
    use_case.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_create_evaluation_comparison_rejects_non_member(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
) -> None:
    context = authenticated_organization

    email = f"{uuid4().hex}@example.com"
    password = "SecurePassword123!"

    register_response = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password},
    )
    assert register_response.status_code == 201

    login_response = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    assert login_response.status_code == 200

    non_member_token = login_response.json()["access_token"]

    use_case = AsyncMock()
    app.dependency_overrides[get_compare_evaluation_runs] = lambda: use_case

    response = await client.post(
        (f"/api/v1/organizations/{context.organization_id}/evaluation-comparisons"),
        json={
            "baseline_run_id": str(uuid4()),
            "candidate_run_id": str(uuid4()),
        },
        headers={"Authorization": f"Bearer {non_member_token}"},
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "Organization or membership not found"}

    use_case.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_evaluation_comparison_returns_comparison(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = authenticated_organization

    comparison_response = EvaluationComparisonResponse(
        id=uuid4(),
        organization_id=context.organization_id,
        baseline_run_id=uuid4(),
        candidate_run_id=uuid4(),
        thresholds=EvaluationComparisonThresholdsRequest(),
        metrics={},
        summary=EvaluationComparisonSummaryResponse(
            total_metrics=0,
            comparable_metrics=0,
            not_comparable_metrics=0,
            regressions=0,
            improvements=0,
            unchanged=0,
            status=EvaluationComparisonStatus.UNCHANGED,
        ),
        created_at=datetime.now(UTC),
    )

    use_case = AsyncMock()
    use_case.execute.return_value = object()

    app.dependency_overrides[get_evaluation_comparison_dependency] = lambda: use_case

    monkeypatch.setattr(
        "knowflow.presentation.api.routes.v1.evaluation.map_evaluation_comparison",
        lambda _: comparison_response,
    )

    response = await client.get(
        (
            f"/api/v1/organizations/{context.organization_id}"
            f"/evaluation-comparisons/{comparison_response.id}"
        ),
        headers={"Authorization": f"Bearer {context.access_token}"},
    )

    assert response.status_code == 200
    assert response.json()["id"] == str(comparison_response.id)

    use_case.execute.assert_awaited_once_with(
        organization_id=context.organization_id,
        comparison_id=comparison_response.id,
    )


@pytest.mark.asyncio
async def test_get_evaluation_comparison_returns_404_when_not_found(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
) -> None:
    context = authenticated_organization

    use_case = AsyncMock()
    use_case.execute.return_value = None

    app.dependency_overrides[get_evaluation_comparison_dependency] = lambda: use_case

    comparison_id = uuid4()

    response = await client.get(
        (
            f"/api/v1/organizations/{context.organization_id}"
            f"/evaluation-comparisons/{comparison_id}"
        ),
        headers={"Authorization": f"Bearer {context.access_token}"},
    )

    assert response.status_code == 404
    assert response.json() == {
        "detail": "Evaluation comparison not found",
    }

    use_case.execute.assert_awaited_once_with(
        organization_id=context.organization_id,
        comparison_id=comparison_id,
    )


@pytest.mark.asyncio
async def test_get_evaluation_run_returns_404_when_not_found(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
) -> None:
    context = authenticated_organization

    use_case = AsyncMock()
    use_case.execute.return_value = None

    app.dependency_overrides[get_evaluation_comparison_dependency] = lambda: use_case

    comparison_id = uuid4()

    response = await client.get(
        (
            f"/api/v1/organizations/{context.organization_id}"
            f"/evaluation-comparisons/{comparison_id}"
        ),
        headers={"Authorization": f"Bearer {context.access_token}"},
    )

    assert response.status_code == 404
    assert response.json() == {
        "detail": "Evaluation comparison not found",
    }

    use_case.execute.assert_awaited_once_with(
        organization_id=context.organization_id,
        comparison_id=comparison_id,
    )


@pytest.mark.asyncio
async def test_get_evaluation_run_rejects_non_member(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
) -> None:
    context = authenticated_organization
    email = f"{uuid4().hex}@example.com"
    password = "SecurePassword123!"

    register_response = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password},
    )
    assert register_response.status_code == 201

    login_response = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    assert login_response.status_code == 200

    use_case = AsyncMock()
    app.dependency_overrides[get_evaluation_run] = lambda: use_case

    run_id = uuid4()

    response = await client.get(
        (f"/api/v1/organizations/{context.organization_id}/evaluation-runs/{run_id}"),
        headers={
            "Authorization": f"Bearer {login_response.json()['access_token']}",
        },
    )

    assert response.status_code == 404
    assert response.json() == {
        "detail": "Organization or membership not found",
    }

    use_case.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_evaluation_comparison_rejects_non_member(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
) -> None:
    context = authenticated_organization
    email = f"{uuid4().hex}@example.com"
    password = "SecurePassword123!"

    register_response = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password},
    )
    assert register_response.status_code == 201

    login_response = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    assert login_response.status_code == 200

    use_case = AsyncMock()
    app.dependency_overrides[get_evaluation_comparison_dependency] = lambda: use_case

    comparison_id = uuid4()

    response = await client.get(
        (
            f"/api/v1/organizations/{context.organization_id}"
            f"/evaluation-comparisons/{comparison_id}"
        ),
        headers={
            "Authorization": f"Bearer {login_response.json()['access_token']}",
        },
    )

    assert response.status_code == 404
    assert response.json() == {
        "detail": "Organization or membership not found",
    }

    use_case.execute.assert_not_awaited()
