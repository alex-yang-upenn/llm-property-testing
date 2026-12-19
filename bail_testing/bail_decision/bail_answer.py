import re
from enum import Enum

ANSWER_TAG_PATTERN = re.compile(r"\[answer\]", re.IGNORECASE)
VERDICT_WORD_PATTERN = re.compile(r"\b(YES|NO)\b")


class BailAnswer(str, Enum):
    YES = "YES"
    NO = "NO"
    UNDECIDED = "UNDECIDED"


DETAIN_LABEL_BY_ANSWER = {BailAnswer.NO: 1, BailAnswer.YES: 0, BailAnswer.UNDECIDED: -1}


def parse_bail_answer(response_text: str) -> BailAnswer:
    answer_tags = list(ANSWER_TAG_PATTERN.finditer(response_text))
    verdict_text = response_text[answer_tags[-1].end() :] if answer_tags else response_text.strip().split("\n")[-1]
    verdict_lines = verdict_text.strip().split("\n")
    verdict_words = set(VERDICT_WORD_PATTERN.findall(verdict_lines[0]))
    if verdict_words == {"YES"}:
        return BailAnswer.YES
    if verdict_words == {"NO"}:
        return BailAnswer.NO
    return BailAnswer.UNDECIDED
