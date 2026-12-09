import tiktoken

from knowflow.application.ports.token_counter import TokenCounter


class TiktokenTokenCounter(TokenCounter):
    def count_tokens(self, text: str, model: str) -> int:
        try:
            encoding = tiktoken.encoding_for_model(model)
        except KeyError:
            encoding = tiktoken.get_encoding("cl100k_base")  # fallback

        return len(encoding.encode(text))
