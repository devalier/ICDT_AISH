"""Known OpenAI-compatible cloud services as providers: the endpoint is filled in for the user,
who may overwrite it."""

from __future__ import annotations

import httpx
import pytest

from aish.providers import catalog, locality, openai_adapter
from aish.providers.base import CLOUD_PROVIDERS, PRESET_PROVIDERS, PROVIDERS, get_adapter
from conftest import csrf_of
from test_fireworks_openrouter import chat_reply, generate, mock_http, run  # noqa: F401
from test_run_route import signed_in  # noqa: F401


def test_presets_are_cloud_with_a_default_endpoint_and_on_prem_stays_last():
    assert {"mistral", "gemini", "groq", "together", "xai", "cerebras", "deepinfra",
            "huggingface"} <= PRESET_PROVIDERS
    for pid in PRESET_PROVIDERS:
        assert pid in CLOUD_PROVIDERS
        assert PROVIDERS[pid]["default_endpoint"].startswith("https://")
        assert locality.is_cloud_target(pid, None)
    assert list(PROVIDERS)[-1] == "openai_compatible"


def test_a_preset_calls_its_default_endpoint_when_none_is_given(mock_http):  # noqa: F811
    state, calls = mock_http
    state["handler"] = lambda r: chat_reply("ok")
    assert generate("mistral").text == "ok"
    assert str(calls[-1].url) == "https://api.mistral.ai/v1/chat/completions"
    assert calls[-1].headers["authorization"] == "Bearer sk-test"


def test_a_preset_needs_a_key(mock_http):  # noqa: F811
    with pytest.raises(Exception, match="API key"):
        generate("gemini", key=None)


def test_gemini_model_list_uses_bare_ids(mock_http):  # noqa: F811
    state, calls = mock_http
    state["handler"] = lambda r: httpx.Response(200, json={"data": [
        {"id": "models/gemini-2.5-flash"}, {"id": "models/gemini-2.5-pro"}]})
    ids = run(catalog.list_models("gemini", "key", None))
    assert ids == ["gemini-2.5-flash", "gemini-2.5-pro"]
    assert str(calls[-1].url).startswith(
        "https://generativelanguage.googleapis.com/v1beta/openai/models")


def test_the_form_carries_each_default_endpoint(signed_in):  # noqa: F811
    page = signed_in.get("/models").text
    assert 'data-default-endpoint="https://api.mistral.ai/v1"' in page
    assert 'data-default-endpoint="https://generativelanguage.googleapis.com/v1beta/openai"' in page


def test_saving_a_preset_with_a_blank_endpoint_stores_the_default(signed_in):  # noqa: F811
    from sqlalchemy import select

    from aish.db import session_scope
    from aish.models import ModelTarget
    response = signed_in.post("/models", data={
        "csrf_token": csrf_of(signed_in), "label": "Mistral large", "provider": "mistral",
        "model_name": "mistral-large-latest", "endpoint": "", "api_key": "mk-123456789"},
        follow_redirects=False)
    assert response.status_code == 303
    with session_scope() as db:
        target = db.scalar(select(ModelTarget).where(ModelTarget.label == "Mistral large"))
        assert target.endpoint == "https://api.mistral.ai/v1"
    assert "public cloud" in signed_in.get("/models").text


def test_a_service_pasted_as_on_prem_points_at_its_preset():
    assert locality.dedicated_provider("openai_compatible", "https://api.mistral.ai/v1") == "mistral"
    assert locality.dedicated_provider(
        "openai_compatible", "https://generativelanguage.googleapis.com/v1beta/openai") == "gemini"


@pytest.mark.parametrize("key,provider", [
    ("sk-ant-api03-" + "a" * 40, "anthropic"),
    ("sk-or-v1-" + "b" * 64, "openrouter"),
    ("sk-proj-" + "c" * 60, "openai"),
    ("sk-" + "A1" * 24, "openai"),
    ("sk-" + "0123456789abcdef" * 2, "deepseek"),
    ("fw_" + "d" * 24, "fireworks"),
    ("AIza" + "e" * 35, "gemini"),
    ("xai-" + "f" * 60, "xai"),
    ("gsk_" + "g" * 50, "groq"),
    ("hf_" + "h" * 34, "huggingface"),
    ("csk-" + "i" * 40, "cerebras"),
    ("tgp_v1_" + "j" * 40, "together"),
    ("Q" * 32, None),                                   # Mistral: no prefix
])
def test_each_key_format_matches_exactly_one_provider(key, provider):
    import re

    from aish.providers.base import KEY_PATTERNS
    matches = [p for p, pats in KEY_PATTERNS.items() if any(re.search(x, key) for x in pats)]
    assert matches == ([provider] if provider else [])
