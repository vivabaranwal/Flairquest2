"""DistilBERT extractive question answering over the computed fact passage.

The model only picks a span of the passage built by facts.py; it never sees
the raw dataset or the internet, and it cannot add facts. The span search is
the same one the old transformers question-answering pipeline used (best
start/end pair inside the passage), written out here because that pipeline
was removed in transformers 5.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Callable

import numpy as np

log = logging.getLogger(__name__)

DEFAULT_MODEL = "distilbert-base-cased-distilled-squad"
MAX_SEQ_LEN = 384
MAX_ANSWER_TOKENS = 30


@dataclass
class Span:
    answer: str
    score: float
    start: int
    end: int


QAFunction = Callable[[str, str], Span]


def model_name() -> str:
    return os.environ.get("QA_MODEL_NAME", "").strip() or DEFAULT_MODEL


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    e = np.exp(x)
    return e / e.sum()


def best_span(
    start_logits: np.ndarray,
    end_logits: np.ndarray,
    context_mask: np.ndarray,
    max_answer_tokens: int = MAX_ANSWER_TOKENS,
) -> tuple[int, int, float]:
    """Best (start, end) token pair inside the context, with its probability."""
    neg = -1e4
    s = np.where(context_mask, start_logits, neg).astype(np.float64)
    e = np.where(context_mask, end_logits, neg).astype(np.float64)
    ps, pe = _softmax(s), _softmax(e)
    scores = np.outer(ps, pe)
    scores = np.triu(scores)  # end >= start
    scores = np.tril(scores, max_answer_tokens - 1)  # span length limit
    scores[~context_mask, :] = 0
    scores[:, ~context_mask] = 0
    flat = int(np.argmax(scores))
    i, j = divmod(flat, scores.shape[1])
    return i, j, float(scores[i, j])


class ExtractiveQA:
    def __init__(self, tokenizer, model, torch_module):
        self.tokenizer = tokenizer
        self.model = model
        self.torch = torch_module

    def __call__(self, question: str, context: str) -> Span:
        enc = self.tokenizer(
            question,
            context,
            truncation="only_second",
            max_length=MAX_SEQ_LEN,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = enc["offset_mapping"][0].tolist()
        seq_ids = enc.sequence_ids(0)
        inputs = {k: enc[k] for k in ("input_ids", "attention_mask") if k in enc}
        with self.torch.no_grad():
            out = self.model(**inputs)
        start = out.start_logits[0].float().numpy()
        end = out.end_logits[0].float().numpy()
        mask = np.array([sid == 1 for sid in seq_ids])
        i, j, score = best_span(start, end, mask)
        char_start, char_end = offsets[i][0], offsets[j][1]
        return Span(context[char_start:char_end], score, char_start, char_end)


def load_qa() -> tuple[QAFunction | None, str]:
    """Load tokenizer and model once. Returns (qa, status); qa is None when
    the model cannot be used, and status says why. Never raises."""
    if os.environ.get("QA_DISABLE", "").strip().lower() in {"1", "true", "yes"}:
        return None, "The QA model is turned off (QA_DISABLE is set)."
    name = model_name()
    try:
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        torch.set_num_threads(max(1, int(os.environ.get("QA_THREADS", "1") or 1)))
        tokenizer = AutoTokenizer.from_pretrained(name)
        model = AutoModelForQuestionAnswering.from_pretrained(name)
        model.eval()
        return ExtractiveQA(tokenizer, model, torch), f"Loaded {name} on CPU."
    except ImportError as exc:
        log.warning("QA model unavailable, missing package: %s", exc)
        return None, "The QA model could not be loaded (PyTorch or transformers is not installed)."
    except MemoryError:
        log.warning("QA model unavailable: out of memory")
        return None, "The QA model could not be loaded (not enough memory)."
    except Exception as exc:  # network, disk, bad model name
        log.warning("QA model unavailable: %s", exc, exc_info=True)
        return None, "The QA model could not be loaded (no network access to Hugging Face or a load error)."
