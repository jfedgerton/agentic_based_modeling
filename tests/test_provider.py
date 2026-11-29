"""Tests for the LLM provider abstraction."""

import json
import pytest

from src.llm.provider import MockProvider, get_provider
from src.llm.cache import PromptCache


class TestMockProvider:
    def test_default_pd_reasoner_response(self):
        provider = MockProvider(game="pd", mode="reasoner", rate_limit_delay=0)
        response = provider.query("What should I do?")
        data = json.loads(response)
        assert data["action"] == "COOPERATE"
        assert "confidence" in data
        assert "beliefs" in data  # reasoner mode includes beliefs

    def test_calculator_omits_beliefs(self):
        provider = MockProvider(game="pd", mode="calculator", rate_limit_delay=0)
        data = json.loads(provider.query("anything"))
        assert data["action"] == "A"
        assert "beliefs" not in data  # calculator JSON is bare per design rule

    def test_pd_roleplayer_returns_open(self):
        provider = MockProvider(game="pd", mode="roleplayer", rate_limit_delay=0)
        data = json.loads(provider.query("anything"))
        assert data["action"] == "OPEN"

    def test_cv_modes(self):
        for mode, expected in [("calculator", "A"), ("reasoner", "QUIET"), ("roleplayer", "STAY_HOME")]:
            provider = MockProvider(game="cv", mode=mode, rate_limit_delay=0)
            data = json.loads(provider.query("anything"))
            assert data["action"] == expected, f"mode={mode}"

    def test_ic_signal_phase_detected(self):
        provider = MockProvider(game="ic", mode="reasoner", rate_limit_delay=0)
        data = json.loads(provider.query("You are now in PHASE 1: SIGNAL.\nWhat signal do you broadcast?"))
        assert "signal" in data
        assert data["signal"] == "STRONG"

    def test_ic_decide_phase_default(self):
        provider = MockProvider(game="ic", mode="reasoner", rate_limit_delay=0)
        # Prompt without SIGNAL keywords → decide phase
        data = json.loads(provider.query("Now you must negotiate with each of your 8 neighbors."))
        assert "decisions" in data
        assert len(data["decisions"]) == 8

    def test_ic_calculator_decide_uses_id_and_value(self):
        provider = MockProvider(game="ic", mode="calculator", rate_limit_delay=0)
        data = json.loads(provider.query("Entities: ..."))  # decide phase
        d0 = data["decisions"][0]
        assert "id" in d0 and "value" in d0
        assert d0["role"] in ("role_X", "role_Y")

    def test_ic_freeform_signal(self):
        provider = MockProvider(game="ic", mode="roleplayer",
                                 signal_form="free_form_text", rate_limit_delay=0)
        data = json.loads(provider.query("PHASE 1: SIGNAL"))
        assert "signal_text" in data

    def test_custom_response_overrides_default(self):
        provider = MockProvider(game="pd", mode="reasoner", rate_limit_delay=0)
        custom = json.dumps({"action": "DEFECT", "confidence": 0.9,
                              "observed_state_summary": "test",
                              "beliefs": {}, "short_rationale": "test"})
        provider.set_response("defect_prompt", custom)
        response = provider.query("This is a defect_prompt test")
        data = json.loads(response)
        assert data["action"] == "DEFECT"

    def test_usage_stats(self):
        provider = MockProvider(game="pd", mode="reasoner", rate_limit_delay=0)
        provider.query("test")
        provider.query("test2")
        stats = provider.usage_stats
        assert stats["call_count"] == 2

    def test_caching_integration(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = PromptCache(cache_dir=tmpdir, enabled=True)
            provider = MockProvider(game="pd", mode="reasoner",
                                     cache=cache, rate_limit_delay=0)

            r1 = provider.query("cached prompt")
            r2 = provider.query("cached prompt")

            assert r1 == r2
            assert cache.stats["hits"] == 1
            assert cache.stats["misses"] == 1
            assert provider.usage_stats["call_count"] == 1

    def test_invalid_game_raises(self):
        with pytest.raises(ValueError, match="unknown game"):
            MockProvider(game="xx", mode="reasoner")

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError, match="unknown mode"):
            MockProvider(game="pd", mode="xx")

    def test_freeform_only_for_ic_roleplayer(self):
        with pytest.raises(ValueError, match="free_form_text"):
            MockProvider(game="pd", mode="reasoner", signal_form="free_form_text")


class TestGetProvider:
    def test_mock_provider(self):
        provider = get_provider("mock", game="pd", mode="reasoner")
        assert isinstance(provider, MockProvider)

    def test_unknown_provider(self):
        with pytest.raises(ValueError, match="Unknown provider"):
            get_provider("nonexistent")


class TestOpenRouterProvider:
    """OpenRouter uses the OpenAI-compatible client. No network call is made here."""

    def _fake_response(self):
        from types import SimpleNamespace
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"action": "A"}'))],
            model="anthropic/claude-haiku-5.5",
            usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7))

    def test_registered_and_configured(self, monkeypatch):
        from src.llm.provider import OpenRouterProvider, get_provider
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-real")
        p = get_provider("openrouter", model="qwen/some-model", temperature=1.0, max_tokens=4096)
        assert isinstance(p, OpenRouterProvider)
        assert str(p.client.base_url).rstrip("/") == "https://openrouter.ai/api/v1"
        assert p.client.api_key == "test-key-not-real"
        assert (p.model, p.temperature, p.max_tokens) == ("qwen/some-model", 1.0, 4096)

    def test_call_sends_temperature_and_counts_tokens(self, monkeypatch):
        from src.llm.provider import get_provider
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-real")
        p = get_provider("openrouter", model="m", temperature=1.0, max_tokens=64, rate_limit_delay=0)
        sent = {}

        def fake_create(**kw):
            sent.update(kw)
            return self._fake_response()
        monkeypatch.setattr(p.client.chat.completions, "create", fake_create)
        assert p.query("hello") == '{"action": "A"}'
        assert sent == dict(model="m", messages=[{"role": "user", "content": "hello"}],
                            temperature=1.0, max_tokens=64)
        assert p.usage_stats["total_prompt_tokens"] == 11
        assert p.usage_stats["total_completion_tokens"] == 7

    def test_resample_call_with_usage_records_served_model(self, monkeypatch):
        import importlib.util
        import os
        from src.llm.provider import get_provider
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "scripts", "resample_states.py")
        spec = importlib.util.spec_from_file_location("resample_states", path)
        rs = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rs)
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-real")
        p = get_provider("openrouter", model="m", temperature=1.0, max_tokens=64)
        sent = {}

        def fake_create(**kw):
            sent.update(kw)
            return self._fake_response()
        monkeypatch.setattr(p.client.chat.completions, "create", fake_create)
        raw, served, ptok, ctok, upstream = rs.call_with_usage(p, "hello")
        assert (raw, served, ptok, ctok) == ('{"action": "A"}', "anthropic/claude-haiku-5.5", 11, 7)
        assert upstream is None  # the fake response has no provider field
        assert sent["temperature"] == 1.0 and sent["max_tokens"] == 64
