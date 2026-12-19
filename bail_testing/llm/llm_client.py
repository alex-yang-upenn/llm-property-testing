import os
from pathlib import Path

import tiktoken
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

PRICES_PER_MILLION_TOKENS = {
    "gpt-6.1-sol": (2.00, 10.00),
}

TOKEN_ENCODING = tiktoken.get_encoding("o200k_base")
TOKENS_PER_MESSAGE = 3
REPLY_PRIMING_TOKENS = 3


def count_chat_prompt_tokens(system_prompt: str, user_prompt: str) -> int:
    message_tokens = sum(
        TOKENS_PER_MESSAGE + len(TOKEN_ENCODING.encode(role)) + len(TOKEN_ENCODING.encode(content))
        for role, content in (("system", system_prompt), ("user", user_prompt))
    )
    return message_tokens + REPLY_PRIMING_TOKENS


class LLMClient:
    def __init__(self, model_name: str, max_completion_tokens: int) -> None:
        self.model_name = model_name
        self.max_completion_tokens = max_completion_tokens
        self.input_price_per_million, self.output_price_per_million = PRICES_PER_MILLION_TOKENS[model_name]
        self.openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], max_retries=8)

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        response = self.openai_client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            max_completion_tokens=self.max_completion_tokens,
            store=False,
        )
        return response.choices[0].message.content

    def cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            prompt_tokens * self.input_price_per_million + completion_tokens * self.output_price_per_million
        ) / 1_000_000
