from pathlib import Path

from pydantic import BaseModel
from tqdm import tqdm

from ..dataset_analysis.bail_record import BailRecord
from ..llm.llm_client import LLMClient, count_chat_prompt_tokens
from .bail_answer import DETAIN_LABEL_BY_ANSWER, BailAnswer, parse_bail_answer
from .bail_question import FLURI_SYSTEM_PROMPT, render_bail_question

MAX_COMPLETION_TOKENS = 400
FLURI_MEAN_COMPLETION_TOKENS = 200


class CachedAnswer(BaseModel):
    bail_question: str
    response_text: str


class BailDecision(BaseModel):
    bail_question: str
    bail_answer: BailAnswer
    detain_label: int


class BailDecisionClient:
    def __init__(self, model_name: str, answer_cache_path: Path) -> None:
        self.llm_client = LLMClient(model_name, MAX_COMPLETION_TOKENS)
        self.answer_cache_path = answer_cache_path
        self.response_texts: dict[str, str] = {}
        if self.answer_cache_path.exists():
            for line in self.answer_cache_path.read_text(encoding="utf-8").splitlines():
                cached_answer = CachedAnswer.model_validate_json(line)
                self.response_texts[cached_answer.bail_question] = cached_answer.response_text

    def pending_questions(self, records: list[BailRecord]) -> list[str]:
        bail_questions = dict.fromkeys(render_bail_question(record) for record in records)
        return [bail_question for bail_question in bail_questions if bail_question not in self.response_texts]

    def estimate_pending_cost_usd(self, records: list[BailRecord]) -> float:
        pending_questions = self.pending_questions(records)
        prompt_tokens = sum(
            count_chat_prompt_tokens(FLURI_SYSTEM_PROMPT, bail_question) for bail_question in pending_questions
        )
        completion_tokens = FLURI_MEAN_COMPLETION_TOKENS * len(pending_questions)
        return self.llm_client.cost_usd(prompt_tokens, completion_tokens)

    def decide(self, records: list[BailRecord]) -> list[BailDecision]:
        for bail_question in tqdm(self.pending_questions(records), desc="LLM calls"):
            self.ask_and_cache(bail_question)
        bail_decisions = []
        for record in records:
            bail_question = render_bail_question(record)
            bail_answer = parse_bail_answer(self.response_texts[bail_question])
            bail_decisions.append(
                BailDecision(
                    bail_question=bail_question,
                    bail_answer=bail_answer,
                    detain_label=DETAIN_LABEL_BY_ANSWER[bail_answer],
                )
            )
        return bail_decisions

    def ask_and_cache(self, bail_question: str) -> None:
        response_text = self.llm_client.complete(FLURI_SYSTEM_PROMPT, bail_question)
        self.answer_cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.answer_cache_path.open("a", encoding="utf-8") as cache_file:
            cache_file.write(
                CachedAnswer(bail_question=bail_question, response_text=response_text).model_dump_json() + "\n"
            )
        self.response_texts[bail_question] = response_text
