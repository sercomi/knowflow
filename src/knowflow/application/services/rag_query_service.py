from datetime import UTC, datetime
from time import perf_counter

from knowflow.application.dto.citation import Citation
from knowflow.application.dto.llm_request import LLMRequest
from knowflow.application.dto.operation_metric import OperationMetric
from knowflow.application.dto.rag_config import RAGConfig
from knowflow.application.dto.rag_query import RAGQuery
from knowflow.application.dto.rag_response import RAGResponse
from knowflow.application.dto.rag_token_budget import RAGTokenBudget
from knowflow.application.dto.retrieved_context import RetrievedContext
from knowflow.application.exceptions.no_evidence_fits_token_budget import (
    NoEvidenceFitsTokenBudget,
)
from knowflow.application.ports.llm_provider import LLMProvider
from knowflow.application.ports.metrics_recorder import MetricsRecorder
from knowflow.application.ports.token_counter import TokenCounter
from knowflow.application.services.context_builder import ContextBuilder
from knowflow.application.services.rag_prompt_builder import RAGPromptBuilder
from knowflow.application.services.rag_token_budget_calculator import (
    RAGTokenBudgetCalculator,
)
from knowflow.application.services.retrieval_service import RetrievalService


class RAGQueryService:
    def __init__(
        self,
        *,
        retrieval_service: RetrievalService,
        token_budget_calculator: RAGTokenBudgetCalculator,
        context_builder: ContextBuilder,
        prompt_builder: RAGPromptBuilder,
        llm_provider: LLMProvider,
        token_counter: TokenCounter,
        metrics_recorder: MetricsRecorder,
        safety_margin_tokens: int = 256,
    ) -> None:
        if safety_margin_tokens < 0:
            raise ValueError("safety_margin_tokens must be greater than or equal to 0")

        self._retrieval_service = retrieval_service
        self._token_budget_calculator = token_budget_calculator
        self._context_builder = context_builder
        self._prompt_builder = prompt_builder
        self._llm_provider = llm_provider
        self._token_counter = token_counter
        self._metrics_recorder = metrics_recorder
        self._safety_margin_tokens = safety_margin_tokens

    async def execute(
        self,
        *,
        query: RAGQuery,
        config: RAGConfig,
        contexts: tuple[RetrievedContext, ...] | None = None,
    ) -> RAGResponse:

        if contexts is None:
            contexts = await self._retrieval_service.retrieve(
                organization_id=query.organization_id,
                query=query.query,
                limit=config.retrieval_limit,
            )

        if not contexts:
            return RAGResponse(
                answer="No dispongo de evidencias suficientes para responder.",
                citations=(),
                input_tokens=0,
                output_tokens=0,
                latency_ms=0,
                abstained=True,
            )

        system_prompt = self._prompt_builder.build_system_prompt()
        user_prompt_template = self._prompt_builder.get_user_prompt_template()
        evidence_ids = ", ".join(sorted(context.evidence_id for context in contexts))

        token_budget = RAGTokenBudget(
            max_context_tokens=config.max_context_tokens,
            max_output_tokens=config.max_output_tokens,
            safety_margin_tokens=self._safety_margin_tokens,
        )

        context_tokens = self._token_budget_calculator.calculate(
            system_prompt=system_prompt,
            user_prompt_template=user_prompt_template,
            query=query.query,
            evidence_ids=evidence_ids,
            model=config.model,
            budget=token_budget,
            model_context_window=config.model_context_window,
        )

        built_context = None
        user_prompt = ""

        while context_tokens >= 1:
            try:
                candidate_context = self._context_builder.build(
                    contexts=contexts,
                    model=config.model,
                    max_tokens=context_tokens,
                )
            except NoEvidenceFitsTokenBudget:
                break
            candidate_prompt = self._prompt_builder.build_user_prompt(
                query=query.query,
                context=candidate_context,
            )

            prompt_tokens = self._token_counter.count_tokens(
                f"{system_prompt}\n{candidate_prompt}",
                config.model,
            )

            total_tokens = (
                prompt_tokens + config.max_output_tokens + self._safety_margin_tokens
            )

            if total_tokens <= config.model_context_window:
                built_context = candidate_context
                user_prompt = candidate_prompt
                break

            overflow = total_tokens - config.model_context_window
            context_tokens -= max(1, overflow)

        if built_context is None:
            return RAGResponse(
                answer="No dispongo de evidencias suficientes para responder.",
                citations=(),
                input_tokens=0,
                output_tokens=0,
                latency_ms=0,
                abstained=True,
            )

        started_at = perf_counter()

        try:
            llm_response = await self._llm_provider.generate(
                LLMRequest(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    model=config.model,
                    temperature=config.temperature,
                    max_tokens=config.max_output_tokens,
                )
            )
        except Exception as exc:
            await self._metrics_recorder.record(
                OperationMetric(
                    organization_id=query.organization_id,
                    operation="rag_generation",
                    provider=None,
                    model=None,
                    latency_ms=int((perf_counter() - started_at) * 1000),
                    input_tokens=0,
                    output_tokens=0,
                    estimated_cost=None,
                    status="error",
                    error_type=type(exc).__name__,
                    created_at=datetime.now(UTC),
                )
            )
            raise

        await self._metrics_recorder.record(
            OperationMetric(
                organization_id=query.organization_id,
                operation="rag_generation",
                provider=llm_response.provider,
                model=llm_response.model,
                latency_ms=llm_response.latency_ms,
                input_tokens=llm_response.input_tokens,
                output_tokens=llm_response.output_tokens,
                estimated_cost=None,
                status="success",
                error_type=None,
                created_at=datetime.now(UTC),
            )
        )

        if llm_response.abstained:
            return RAGResponse(
                answer=llm_response.content,
                citations=(),
                input_tokens=llm_response.input_tokens,
                output_tokens=llm_response.output_tokens,
                latency_ms=llm_response.latency_ms,
                abstained=True,
            )

        contexts_by_id = {
            evidence.evidence_id: evidence.context
            for evidence in built_context.evidences
        }

        valid_evidence_ids = tuple(
            evidence_id
            for evidence_id in llm_response.evidence_ids
            if evidence_id in contexts_by_id
        )

        if not valid_evidence_ids:
            return RAGResponse(
                answer="No dispongo de evidencias suficientes para responder.",
                citations=(),
                input_tokens=llm_response.input_tokens,
                output_tokens=llm_response.output_tokens,
                latency_ms=llm_response.latency_ms,
                abstained=True,
            )

        citations = tuple(
            Citation(
                evidence_id=evidence_id,
                document_id=contexts_by_id[evidence_id].document_id,
                document_version_id=contexts_by_id[evidence_id].document_version_id,
                chunk_id=contexts_by_id[evidence_id].chunk_id,
                chunk_index=contexts_by_id[evidence_id].chunk_index,
                content=contexts_by_id[evidence_id].content,
                page_numbers=contexts_by_id[evidence_id].page_numbers,
                start_char=contexts_by_id[evidence_id].start_char,
                end_char=contexts_by_id[evidence_id].end_char,
            )
            for evidence_id in valid_evidence_ids
        )

        return RAGResponse(
            answer=llm_response.content,
            citations=citations,
            input_tokens=llm_response.input_tokens,
            output_tokens=llm_response.output_tokens,
            latency_ms=llm_response.latency_ms,
            abstained=False,
            evaluation_contexts=tuple(
                evidence.context.content for evidence in built_context.evidences
            ),
        )
