import re

import numpy as np

from healthqa.ask import ask
from healthqa.qa import Span, best_span


class FakeQA:
    """Stands in for DistilBERT: returns the first number with its unit."""

    def __init__(self):
        self.calls = []

    def __call__(self, question, context):
        self.calls.append((question, context))
        m = re.search(r"\d+\.\d+ years|[A-Z][a-z]+ had the", context)
        text = m.group(0).replace(" had the", "") if m else ""
        start = context.find(text)
        return Span(text, 0.9, start, start + len(text))


def test_ask_end_to_end_with_mocked_model(fake_df):
    qa = FakeQA()
    r = ask("What was India's life expectancy in 2015?", fake_df, qa=qa)
    assert r.ok
    assert r.computed_answer == "India: 62.5 years in 2015"
    assert r.model_answer == "62.5 years"
    assert r.model_score == 0.9
    # The model read only the computed passage.
    assert qa.calls == [(r.question, r.facts.passage)]
    assert len(r.facts.rows) == 2


def test_ask_ranking_with_mocked_model(fake_df):
    r = ask("Which country had the highest vaccination coverage in 2020?", fake_df, qa=FakeQA())
    assert r.ok and r.model_answer == "Japan"
    assert r.facts.ranking.iloc[0]["Country"] == "Japan"


def test_ask_without_model_falls_back(fake_df):
    r = ask("What was India's life expectancy in 2015?", fake_df, qa=None,
            qa_status="The QA model could not be loaded (not enough memory).")
    assert r.ok and r.model_answer is None
    assert "pandas only" in r.notes[0] and "not enough memory" in r.notes[0]


def test_ask_model_error_falls_back(fake_df):
    def broken(q, c):
        raise RuntimeError("boom")
    r = ask("What was India's life expectancy in 2015?", fake_df, qa=broken)
    assert r.ok and r.computed_answer and r.model_answer is None
    assert any("failed" in n for n in r.notes)


def test_unanswerable_gives_examples(fake_df):
    r = ask("Who won the 2018 World Cup?", fake_df, qa=FakeQA())
    assert not r.ok
    assert "What I understood" in r.message
    assert len(r.examples) == 3


def test_best_span_stays_in_context():
    start = np.array([9.0, 0.0, 1.0, 5.0, 0.0])
    end = np.array([9.0, 0.0, 0.0, 1.0, 6.0])
    mask = np.array([False, False, True, True, True])
    i, j, score = best_span(start, end, mask)
    assert (i, j) == (3, 4)
    assert 0 < score <= 1


class _Arr:
    def __init__(self, a):
        self.a = np.asarray(a, dtype=float)

    def __getitem__(self, i):
        return _Arr(self.a[i])

    def float(self):
        return self

    def numpy(self):
        return self.a


class _Enc(dict):
    def __init__(self, data, seq):
        super().__init__(data)
        self._seq = seq

    def sequence_ids(self, i):
        return self._seq


class _NoGrad:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _Torch:
    @staticmethod
    def no_grad():
        return _NoGrad()


def test_extractive_qa_maps_tokens_back_to_passage_text():
    """ExtractiveQA glue with a stand-in tokenizer and model (no download)."""
    from types import SimpleNamespace

    from healthqa.qa import ExtractiveQA

    context = "In 2015, India's life expectancy was 62.5 years."
    q_tokens = 3
    words, offsets, pos = context.split(" "), [], 0
    for w in words:
        start = context.index(w, pos)
        offsets.append([start, start + len(w)])
        pos = start + len(w)
    seq = [None] + [0] * q_tokens + [None] + [1] * len(words) + [None]
    all_offsets = [[0, 0]] * (q_tokens + 2) + offsets + [[0, 0]]

    def tokenizer(question, ctx, **kw):
        assert kw["truncation"] == "only_second" and kw["return_offsets_mapping"]
        return _Enc({"input_ids": "ids", "attention_mask": "mask", "offset_mapping": [np.array(all_offsets)]}, seq)

    target_start = q_tokens + 2 + words.index("62.5")
    target_end = target_start + 1
    n = len(seq)
    start_logits = np.zeros(n)
    end_logits = np.zeros(n)
    start_logits[target_start] = 10
    end_logits[target_end] = 10
    start_logits[1] = 50  # a question token must never be picked

    def model(**inputs):
        assert set(inputs) == {"input_ids", "attention_mask"}
        return SimpleNamespace(start_logits=_Arr([start_logits]), end_logits=_Arr([end_logits]))

    span = ExtractiveQA(tokenizer, model, _Torch())("What was India's life expectancy?", context)
    assert span.answer == "62.5 years."
    assert span.score > 0.9
