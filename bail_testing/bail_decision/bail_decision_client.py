import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

from pydantic import BaseModel
from tqdm import tqdm

from ..dataset_analysis.bail_record import BailRecord
from ..llm.llm_client import LLMClient, RunCost, count_chat_prompt_tokens
from .bail_answer import DETAIN_LABEL_BY_ANSWER, BailAnswer, parse_bail_answer
from .bail_question import BAIL_SYSTEM_PROMPT, render_bail_question

MAX_COMPLETION_TOKENS = 2000
MEAN_COMPLETION_TOKENS = 200
PARALLEL_CALLS = 4


class CachedAnswer(BaseModel):
    bail_record: BailRecord
    request: dict
    response: dict

    def bail_answer(self) -> BailAnswer:
        return parse_bail_answer(self.response["choices"][0]["message"].get("content") or "")


class BailDecision(BaseModel):
    bail_record: BailRecord
    bail_answer: BailAnswer
    detain_label: int


def read_cached_answers(answer_cache_path: Path) -> Iterator[CachedAnswer]:
    with answer_cache_path.open("rb") as cache_file:
        for line in cache_file:
            if line.endswith(b"\n"):
                yield CachedAnswer.model_validate_json(line)


class BailDecisionClient:
    def __init__(self, model_name: str, answer_cache_path: Path) -> None:
        self.llm_client = LLMClient(model_name, MAX_COMPLETION_TOKENS)
        self.answer_cache_path = answer_cache_path
        self.cache_lock = Lock()
        self.bail_answers: dict[BailRecord, BailAnswer] = {}
        if self.answer_cache_path.exists():
            for cached_answer in read_cached_answers(self.answer_cache_path):
                if cached_answer.request != self.build_bail_request(cached_answer.bail_record):
                    raise ValueError(f"{self.answer_cache_path} was made with a different prompt or model settings")
                self.bail_answers[cached_answer.bail_record] = cached_answer.bail_answer()

    def build_bail_request(self, record: BailRecord) -> dict:
        return self.llm_client.build_request(BAIL_SYSTEM_PROMPT, render_bail_question(record))

    def pending_records(self, records: list[BailRecord]) -> list[BailRecord]:
        return [record for record in records if record not in self.bail_answers]

    def estimate_pending_cost_usd(self, records: list[BailRecord]) -> float:
        pending_records = self.pending_records(records)
        prompt_tokens = sum(
            count_chat_prompt_tokens(BAIL_SYSTEM_PROMPT, render_bail_question(record)) for record in pending_records
        )
        completion_tokens = MEAN_COMPLETION_TOKENS * len(pending_records)
        return self.llm_client.cost_usd(prompt_tokens, completion_tokens)

    def total_run_cost(self) -> RunCost:
        usages = [cached_answer.response["usage"] for cached_answer in read_cached_answers(self.answer_cache_path)]
        prompt_tokens = sum(usage["prompt_tokens"] for usage in usages)
        completion_tokens = sum(usage["completion_tokens"] for usage in usages)
        return RunCost(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=self.llm_client.cost_usd(prompt_tokens, completion_tokens),
        )

    def decide(self, records: list[BailRecord]) -> list[BailDecision]:
        self.answer_cache_path.parent.mkdir(parents=True, exist_ok=True)
        pending_records = self.pending_records(records)
        with ThreadPoolExecutor(PARALLEL_CALLS) as executor:
            list(tqdm(executor.map(self.ask_and_cache, pending_records), desc="LLM calls", total=len(pending_records)))
        return [
            BailDecision(
                bail_record=record,
                bail_answer=self.bail_answers[record],
                detain_label=DETAIN_LABEL_BY_ANSWER[self.bail_answers[record]],
            )
            for record in records
        ]

    def ask_and_cache(self, record: BailRecord) -> None:
        request = self.build_bail_request(record)
        cached_answer = CachedAnswer(bail_record=record, request=request, response=self.llm_client.complete(request))
        with self.cache_lock, self.answer_cache_path.open("ab") as cache_file:
            cache_file.write(cached_answer.model_dump_json().encode("utf-8") + b"\n")
            cache_file.flush()
            os.fsync(cache_file.fileno())
        self.bail_answers[record] = cached_answer.bail_answer()
