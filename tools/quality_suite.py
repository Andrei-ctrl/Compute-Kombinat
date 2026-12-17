"""Fixed offline quality suite used to compare inference configurations."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Callable


@dataclass(frozen=True)
class QualityCase:
    case_id: str
    category: str
    prompt: str
    validator: str = "nonempty"
    expected: str | None = None


_CASES = [
    ("math", "What is 2 + 2?", "4"),
    ("math", "What is 9 multiplied by 7?", "63"),
    ("math", "What is 144 divided by 12?", "12"),
    ("math", "What is the square root of 81?", "9"),
    ("math", "What is 15 minus 8?", "7"),
    ("logic", "Answer with the missing word: red, green, __, blue.", "yellow"),
    ("logic", "Which is larger, 0.8 or 0.08?", "0.8"),
    ("logic", "Are all squares rectangles? Answer yes or no.", "yes"),
    ("logic", "What comes next: 2, 4, 6, 8, __?", "10"),
    ("logic", "What is the opposite of 'increase'?", "decrease"),
    ("language", "Give one synonym for fast.", None),
    ("language", "Give one antonym for empty.", None),
    ("language", "Explain latency in one sentence.", None),
    ("language", "Translate 'hello' into Russian.", None),
    ("language", "Write one polite request for help.", None),
    ("coding", "Name the Python keyword used to define a function.", "def"),
    ("coding", "What HTTP status means 'Not Found'?", "404"),
    ("coding", "Name the data format commonly enclosed in curly braces.", "json"),
    ("coding", "What does CPU stand for?", "central processing unit"),
    ("coding", "What does RPC stand for?", "remote procedure call"),
    ("structured", "Return JSON with keys status and value. status must be ok and value must be 2.", "{\"status\":\"ok\",\"value\":2}"),
    ("structured", "Return JSON with keys name and count. name must be test and count must be 3.", "{\"name\":\"test\",\"count\":3}"),
    ("structured", "Return JSON with keys ready and workers. ready must be true and workers must be 2.", "{\"ready\":true,\"workers\":2}"),
    ("structured", "Return JSON with keys model and quant. model must be qwen and quant must be Q4.", "{\"model\":\"qwen\",\"quant\":\"Q4\"}"),
    ("structured", "Return JSON with keys ok and error. ok must be true and error must be null.", "{\"ok\":true,\"error\":null}"),
    ("russian", "Ответь одним словом: что измеряет tok/s?", "токены"),
    ("russian", "Переведи на русский: distributed inference.", "распределённый инференс"),
    ("russian", "Как называется память для временных данных процессора?", "оперативная"),
    ("russian", "Ответь да или нет: RPC передаёт запрос другому процессу?", "да"),
    ("russian", "Назови одно преимущество пакетной обработки.", None),
]


QUALITY_CASES: tuple[QualityCase, ...] = tuple(
    QualityCase(
        case_id=f"q{index:02d}",
        category=category,
        prompt=prompt,
        validator="json" if category == "structured" else ("contains" if expected else "nonempty"),
        expected=expected,
    )
    for index, (category, prompt, expected) in enumerate(_CASES, 1)
)


def suite_payload() -> list[dict[str, str | None]]:
    return [case.__dict__.copy() for case in QUALITY_CASES]


def validate_response(case: QualityCase, response: str | None) -> tuple[bool, str]:
    text = str(response or "").strip()
    if not text:
        return False, "empty_response"
    if case.validator == "nonempty":
        return True, "nonempty"
    if case.validator == "json":
        try:
            actual = json.loads(text)
            expected = json.loads(str(case.expected))
        except (TypeError, ValueError, json.JSONDecodeError):
            return False, "invalid_json"
        return (actual == expected, "json_match" if actual == expected else "json_mismatch")
    expected = str(case.expected or "").lower()
    normalized = re.sub(r"\s+", " ", text.lower()).strip()
    if expected in normalized:
        return True, "expected_text_found"
    return False, "expected_text_missing"
