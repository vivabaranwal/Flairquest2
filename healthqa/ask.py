"""ask(): question in, computed facts and the model's extracted span out."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

from .facts import EXAMPLE_QUESTIONS, Facts, build_facts
from .limits import InvalidQuestion, validate_question
from .parse import ParsedQuestion, parse_question
from .qa import QAFunction

log = logging.getLogger(__name__)

LOW_CONFIDENCE = 0.2
GENERIC_ERROR = "Something went wrong while answering. Please try another question."


@dataclass
class AskResult:
    ok: bool
    question: str = ""
    parsed: ParsedQuestion | None = None
    facts: Facts | None = None
    computed_answer: str = ""
    model_answer: str | None = None
    model_score: float | None = None
    notes: list[str] = field(default_factory=list)
    message: str = ""
    examples: list[str] = field(default_factory=list)


def ask(
    question: object,
    df: pd.DataFrame,
    qa: QAFunction | None = None,
    qa_status: str = "",
) -> AskResult:
    try:
        text = validate_question(question)
    except InvalidQuestion as exc:
        return AskResult(ok=False, message=str(exc), examples=EXAMPLE_QUESTIONS[:3])
    try:
        countries = sorted(map(str, df["Country"].unique()))
        regions = sorted(map(str, df["Region"].unique()))
        parsed = parse_question(text, countries, regions)
        facts = build_facts(df, parsed)
        if not facts.ok:
            return AskResult(
                ok=False, question=text, parsed=parsed, facts=facts,
                message=facts.message, examples=EXAMPLE_QUESTIONS[:3],
            )
        result = AskResult(
            ok=True, question=text, parsed=parsed, facts=facts,
            computed_answer=facts.answer,
        )
        if qa is None:
            result.notes.append(
                (qa_status + " " if qa_status else "")
                + "Showing the answer computed with pandas only."
            )
            return result
        try:
            span = qa(text, facts.passage)
            result.model_answer = span.answer.strip()
            result.model_score = span.score
            if span.score < LOW_CONFIDENCE or not result.model_answer:
                result.notes.append(
                    "The model's confidence is low; rely on the computed answer."
                )
        except Exception:
            log.exception("QA step failed")
            result.notes.append(
                "The QA model failed on this question. Showing the answer computed with pandas only."
            )
        return result
    except Exception:
        log.exception("ask() failed")
        return AskResult(ok=False, message=GENERIC_ERROR, examples=EXAMPLE_QUESTIONS[:3])
