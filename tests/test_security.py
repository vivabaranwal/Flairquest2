"""Security rules: input limits, rate limiting, no stack traces, server config."""

import tomllib
from pathlib import Path

import pytest

from healthqa.ask import GENERIC_ERROR, ask
from healthqa.limits import MAX_QUESTION_CHARS, InvalidQuestion, RateLimiter, validate_question

ROOT = Path(__file__).resolve().parent.parent


def test_oversized_question_rejected(fake_df):
    r = ask("a" * (MAX_QUESTION_CHARS + 1), fake_df)
    assert not r.ok
    assert f"at most {MAX_QUESTION_CHARS} characters" in r.message


def test_empty_and_non_text_rejected():
    for bad in ("", "   ", None, 42):
        with pytest.raises(InvalidQuestion):
            validate_question(bad)


def test_control_characters_removed():
    assert validate_question("India\x00 life\x1b expectancy\n 2015") == "India life expectancy 2015"


def test_rate_limit_blocks_after_limit():
    rl = RateLimiter(limit=3, window=60)
    assert [rl.hit("ip:1", now=t)[0] for t in (0, 1, 2)] == [True, True, True]
    allowed, wait = rl.hit("ip:1", now=3)
    assert not allowed and 1 <= wait <= 60
    assert rl.hit("ip:2", now=3)[0]  # other clients unaffected
    assert rl.hit("ip:1", now=61)[0]  # window passed


def test_rate_limiter_memory_is_bounded():
    rl = RateLimiter(limit=1, window=1, max_keys=10)
    for i in range(100):
        rl.hit(f"k{i}", now=float(i))
    assert len(rl._hits) <= 12


def test_internal_error_has_no_stack_trace(fake_df):
    broken = fake_df.drop(columns=["Vaccination_Coverage"])
    r = ask("Which country had the highest vaccination coverage in 2020?", broken)
    assert not r.ok
    assert r.message == GENERIC_ERROR
    assert "Traceback" not in r.message and "/" not in r.message


def test_streamlit_server_config_is_locked_down():
    cfg = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text())
    assert cfg["client"]["showErrorDetails"] == "none"
    assert cfg["client"]["toolbarMode"] == "viewer"
    assert cfg["server"]["enableCORS"] is True
    assert cfg["server"]["enableXsrfProtection"] is True
    assert cfg["server"]["maxMessageSize"] <= 10
    assert cfg["server"]["maxUploadSize"] <= 1
    assert cfg["browser"]["gatherUsageStats"] is False


def test_escape_neutralises_markdown_and_html():
    import re
    src = (ROOT / "app.py").read_text()
    # esc() is defined in app.py; load just that function without starting Streamlit.
    ns = {"re": re}
    block = src[src.index("_MD_SPECIAL"):src.index("@st.cache_resource")]
    exec(block, ns)
    out = ns["esc"]("<script>alert(1)</script> [x](http://e.vil)")
    assert "<script>" not in out and "](" not in out
