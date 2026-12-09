from typing import Protocol

from knowflow.application.dto.llm_request import LLMRequest
from knowflow.application.dto.llm_response import LLMResponse


class LLMProvider(Protocol):
    async def generate(
        self,
        request: LLMRequest,
    ) -> LLMResponse: ...
