from fastapi import HTTPException, Request, status
from openai import AsyncOpenAI

from knowflow.application.evaluation.answer_evaluator import AnswerEvaluator
from knowflow.application.evaluation.citation_evaluator import CitationEvaluator
from knowflow.application.evaluation.default_evaluation_pipeline_executor import (
    DefaultEvaluationPipelineExecutor,
)
from knowflow.application.evaluation.rag_config_mapper import RAGConfigMapper
from knowflow.application.evaluation.retrieval.retrieval_evaluator import (
    RetrievalEvaluator,
)
from knowflow.application.ports.answer_judge import AnswerJudge
from knowflow.application.ports.evaluation_pipeline_executor import (
    EvaluationPipelineExecutor,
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
from knowflow.config import settings
from knowflow.infrastructure.database.unit_of_work import (
    SqlAlchemyUnitOfWork,
)
from knowflow.infrastructure.evaluation.openai_answer_judge import (
    OpenAIAnswerJudge,
)
from knowflow.presentation.api.dependencies.observability import (
    get_metrics_recorder,
)
from knowflow.presentation.api.dependencies.rag import (
    create_rag_query_service,
    get_retrieval_service,
)


def get_answer_judge(request: Request) -> AnswerJudge:
    return OpenAIAnswerJudge(
        client=validate_evaluation_provider(request),
        model=settings.openai_evaluation_model,
        temperature=settings.openai_evaluation_temperature,
        timeout=settings.openai_evaluation_timeout,
    )


def get_answer_evaluator(request: Request) -> AnswerEvaluator:
    return AnswerEvaluator(
        answer_judge=get_answer_judge(request),
        citation_evaluator=CitationEvaluator(),
        metrics_recorder=get_metrics_recorder(request),
    )


def get_evaluation_pipeline_executor(
    request: Request,
) -> EvaluationPipelineExecutor:
    answer_evaluator = get_answer_evaluator(request)
    retrieval_service = get_retrieval_service(request)

    rag_query_service = create_rag_query_service(
        request,
        retrieval_service=retrieval_service,
    )

    return DefaultEvaluationPipelineExecutor(
        retrieval_service=retrieval_service,
        rag_query_service=rag_query_service,
        retrieval_evaluator=RetrievalEvaluator(),
        answer_evaluator=answer_evaluator,
        rag_config_mapper=RAGConfigMapper(),
    )


def get_execute_evaluation_run(request: Request) -> ExecuteEvaluationRun:
    return ExecuteEvaluationRun(
        uow=SqlAlchemyUnitOfWork(request.app.state.session_factory),
        pipeline_executor=get_evaluation_pipeline_executor(request),
    )


def get_compare_evaluation_runs(request: Request) -> CompareEvaluationRuns:
    return CompareEvaluationRuns(
        uow=SqlAlchemyUnitOfWork(request.app.state.session_factory),
    )


def get_evaluation_run(
    request: Request,
) -> GetEvaluationRun:
    return GetEvaluationRun(
        uow=SqlAlchemyUnitOfWork(request.app.state.session_factory),
    )


def get_evaluation_comparison(
    request: Request,
) -> GetEvaluationComparison:
    return GetEvaluationComparison(
        uow=SqlAlchemyUnitOfWork(request.app.state.session_factory),
    )


def validate_evaluation_provider(request: Request) -> AsyncOpenAI:
    client = request.app.state.openai_client

    if not isinstance(client, AsyncOpenAI):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Evaluation service is not configured",
        )

    return client
