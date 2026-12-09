from importlib.resources import files

from knowflow.application.dto.built_context import BuiltContext


class RAGPromptBuilder:
    def __init__(self) -> None:
        prompts = files("knowflow.application.prompts.rag")

        self._system_template = prompts.joinpath("system.md").read_text(
            encoding="utf-8"
        )
        self._user_template = prompts.joinpath("user.md").read_text(encoding="utf-8")

    def build_system_prompt(self) -> str:
        return self._system_template.strip()

    def get_user_prompt_template(self) -> str:
        return self._user_template.strip()

    def build_user_prompt(
        self,
        *,
        query: str,
        context: BuiltContext,
    ) -> str:
        if not query or not query.strip():
            raise ValueError("query must not be empty")

        evidence_ids = {evidence.evidence_id for evidence in context.evidences}

        if not evidence_ids:
            raise ValueError("context must contain at least one evidence")

        return self._user_template.format(
            query=query.strip(),
            context=context.content,
            evidence_ids=", ".join(sorted(evidence_ids)),
        ).strip()
