"""Non-ASCII API keys: clear error in the provider, and no retries on encoding errors."""

import aiohttp
import litellm
import pytest

from exodus.core.models.llm import LLMConfig
from exodus.core.providers.litellm import LitellmProvider
from exodus.core.providers.retry import _has_encoding_error, call_with_retry

### Fake key; the accented character is the 12th.
FAKE_KEY = "FAKEabcdefg\u00f3hij"


def test_non_ascii_key_rejected_before_opening_session(monkeypatch):
    sessions = []
    monkeypatch.setattr(aiohttp, "ClientSession", lambda *a, **k: sessions.append(1))

    with pytest.raises(ValueError) as excinfo:
        LitellmProvider(LLMConfig(api_key=FAKE_KEY, model="fake/model"))

    message = str(excinfo.value)
    assert "position 12 " in message
    ### Neither the key, nor its pieces, nor the offending character leak.
    for secret in (FAKE_KEY, "FAKEabcdefg", "hij", "\u00f3"):
        assert secret not in message
    ### UnicodeEncodeError would carry the full key in `.object`.
    assert not _has_encoding_error(excinfo.value)
    assert sessions == []


@pytest.mark.asyncio
async def test_encoding_error_in_chain_is_not_retried():
    slept = []
    calls = {"n": 0}

    async def fake_sleep(d):
        slept.append(d)

    async def bad_header():
        ### Same shape litellm produces: transient-looking class, real error 2 levels down.
        calls["n"] += 1
        try:
            try:
                FAKE_KEY.encode("ascii")
            except UnicodeEncodeError:
                raise RuntimeError("provider error")
        except RuntimeError:
            raise litellm.InternalServerError("wrapped", "prov", "model")

    with pytest.raises(litellm.InternalServerError):
        await call_with_retry(bad_header, retries=3, base_delay=0.01, sleep=fake_sleep)

    assert calls["n"] == 1
    assert slept == []


def test_encoding_error_detection_survives_cycles():
    a, b = RuntimeError("a"), RuntimeError("b")
    a.__cause__, b.__cause__ = b, a
    assert _has_encoding_error(a) is False
