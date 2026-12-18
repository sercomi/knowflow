from typing import Protocol

from knowflow.application.dto.answer_evaluation_case import (
    AnswerEvaluationCase,
)
from knowflow.application.dto.answer_judge_result import AnswerJudgeResult


class AnswerJudge(Protocol):
    async def evaluate(
        self,
        case: AnswerEvaluationCase,
    ) -> AnswerJudgeResult: ...
