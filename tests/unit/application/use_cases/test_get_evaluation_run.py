from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from knowflow.application.use_cases.get_evaluation_run import GetEvaluationRun
from knowflow.domain.entities.evaluation_run import EvaluationRun


@pytest.fixture
def uow():
    unit_of_work = AsyncMock()
    unit_of_work.evaluation_runs = AsyncMock()
    unit_of_work.__aenter__.return_value = unit_of_work
    unit_of_work.__aexit__.return_value = None
    return unit_of_work


@pytest.fixture
def use_case(uow):
    return GetEvaluationRun(uow=uow)


@pytest.mark.asyncio
async def test_get_evaluation_run_returns_run_when_found(
    use_case,
    uow,
):
    from knowflow.domain.enums.evaluation_run_mode import EvaluationRunMode
    from knowflow.domain.value_objects.evaluation_run_config import (
        EvaluationRunConfig,
    )

    organization_id = uuid4()
    dataset_id = uuid4()
    dataset_version_id = uuid4()

    evaluation_run = EvaluationRun(
        organization_id=organization_id,
        dataset_id=dataset_id,
        dataset_version_id=dataset_version_id,
        mode=EvaluationRunMode.FULL,
        config=EvaluationRunConfig(
            snapshot={
                "retrieval": {"top_k": 5},
                "generation": {
                    "model": "gpt-4.1-mini",
                    "model_context_window": 128000,
                    "max_context_tokens": 8000,
                    "max_output_tokens": 2000,
                    "temperature": 0.0,
                },
            },
        ),
        expected_case_ids=frozenset({uuid4()}),
    )
    uow.evaluation_runs.get_by_id.return_value = evaluation_run

    result = await use_case.execute(
        organization_id=organization_id,
        run_id=evaluation_run.id,
    )

    assert result is evaluation_run
    uow.evaluation_runs.get_by_id.assert_awaited_once_with(
        run_id=evaluation_run.id,
        organization_id=organization_id,
    )


@pytest.mark.asyncio
async def test_get_evaluation_run_returns_none_when_not_found(
    use_case,
    uow,
):
    organization_id = uuid4()
    run_id = uuid4()
    uow.evaluation_runs.get_by_id.return_value = None

    result = await use_case.execute(
        organization_id=organization_id,
        run_id=run_id,
    )

    assert result is None
    uow.evaluation_runs.get_by_id.assert_awaited_once_with(
        run_id=run_id,
        organization_id=organization_id,
    )
