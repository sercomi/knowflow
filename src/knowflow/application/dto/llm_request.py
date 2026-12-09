from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LLMRequest:
    system_prompt: str
    user_prompt: str
    model: str
    temperature: float = 0.0
    max_tokens: int = 2000

    def __post_init__(self) -> None:
        if not self.system_prompt or not self.system_prompt.strip():
            raise ValueError("system_prompt must not be empty")

        if not self.user_prompt or not self.user_prompt.strip():
            raise ValueError("user_prompt must not be empty")

        if not self.model or not self.model.strip():
            raise ValueError("model must not be empty")

        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature must be between 0.0 and 2.0")

        if self.max_tokens < 1:
            raise ValueError("max_tokens must be greater than or equal to 1")
