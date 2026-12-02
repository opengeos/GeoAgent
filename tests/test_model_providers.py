"""Tests for model provider configuration and resolution."""

from __future__ import annotations

import sys
import types

import pytest

from geoagent.core.config import GeoAgentConfig
from geoagent.core.model import _claude_rejects_sampling_params, resolve_model


def _install_fake_openai_responses_model(monkeypatch):
    """Install a fake Strands OpenAI Responses module."""

    class FakeOpenAIResponsesModel:
        """Capture OpenAI Responses constructor arguments."""

        def __init__(self, **kwargs):
            self.kwargs = kwargs

    module = types.ModuleType("strands.models.openai_responses")
    module.OpenAIResponsesModel = FakeOpenAIResponsesModel
    monkeypatch.setitem(sys.modules, "strands", types.ModuleType("strands"))
    monkeypatch.setitem(
        sys.modules,
        "strands.models",
        types.ModuleType("strands.models"),
    )
    monkeypatch.setitem(sys.modules, "strands.models.openai_responses", module)
    return FakeOpenAIResponsesModel


def _install_fake_openai_model(monkeypatch):
    """Install a fake Strands OpenAI module."""

    class FakeOpenAIModel:
        """Capture OpenAI constructor arguments."""

        def __init__(self, **kwargs):
            self.kwargs = kwargs

    module = types.ModuleType("strands.models.openai")
    module.OpenAIModel = FakeOpenAIModel
    monkeypatch.setitem(sys.modules, "strands", types.ModuleType("strands"))
    monkeypatch.setitem(
        sys.modules,
        "strands.models",
        types.ModuleType("strands.models"),
    )
    monkeypatch.setitem(sys.modules, "strands.models.openai", module)
    return FakeOpenAIModel


def test_litellm_config_is_valid() -> None:
    """Verify that LiteLLM is accepted as a configured provider."""
    cfg = GeoAgentConfig(provider="litellm", model="openai/gpt-5.5")

    assert cfg.provider == "litellm"
    assert cfg.model == "openai/gpt-5.5"


def test_openrouter_config_is_valid() -> None:
    """Verify that OpenRouter is accepted as a configured provider."""
    cfg = GeoAgentConfig(provider="openrouter", model="qwen/qwen3-32b")

    assert cfg.provider == "openrouter"
    assert cfg.model == "qwen/qwen3-32b"


def test_requesty_config_is_valid() -> None:
    """Verify that Requesty is accepted as a configured provider."""
    cfg = GeoAgentConfig(provider="requesty", model="openai/gpt-4o-mini")

    assert cfg.provider == "requesty"
    assert cfg.model == "openai/gpt-4o-mini"


def test_vllm_config_is_valid() -> None:
    """Verify that vLLM is accepted as a configured provider."""
    cfg = GeoAgentConfig(provider="vllm", model="Qwen/Qwen3-4B")

    assert cfg.provider == "vllm"
    assert cfg.model == "Qwen/Qwen3-4B"


def test_max_tokens_defaults_to_provider_auto() -> None:
    """Verify default config leaves output token limits to the provider."""
    assert GeoAgentConfig().max_tokens is None


def test_openai_codex_config_is_valid() -> None:
    """Verify that OpenAI Codex OAuth is accepted as a provider."""
    cfg = GeoAgentConfig(provider="openai-codex", model="gpt-5.5")

    assert cfg.provider == "openai-codex"
    assert cfg.model == "gpt-5.5"


def test_openai_codex_is_default_provider_without_env(monkeypatch) -> None:
    """Verify OpenAI Codex is the default provider."""
    for key in [
        "OPENAI_API_KEY",
        "OPENAI_CODEX_ACCESS_TOKEN",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OLLAMA_HOST",
        "USE_OLLAMA",
        "LITELLM_API_KEY",
        "LITELLM_MODEL",
        "LITELLM_BASE_URL",
        "OPENROUTER_API_KEY",
        "OPENROUTER_MODEL",
        "OPENROUTER_BASE_URL",
        "REQUESTY_API_KEY",
        "VLLM_BASE_URL",
        "VLLM_MODEL_ID",
        "OPENAI_COMPATIBLE_BASE_URL",
        "OPENAI_COMPATIBLE_MODEL",
    ]:
        monkeypatch.delenv(key, raising=False)

    assert GeoAgentConfig().provider == "openai-codex"


def test_openai_codex_can_be_selected_from_environment(monkeypatch) -> None:
    """Verify that Codex OAuth token selects OpenAI Codex by default."""
    for key in [
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OLLAMA_HOST",
        "USE_OLLAMA",
        "LITELLM_API_KEY",
        "LITELLM_MODEL",
        "LITELLM_BASE_URL",
        "OPENROUTER_API_KEY",
        "OPENROUTER_MODEL",
        "OPENROUTER_BASE_URL",
        "REQUESTY_API_KEY",
        "VLLM_BASE_URL",
        "VLLM_MODEL_ID",
        "OPENAI_COMPATIBLE_BASE_URL",
        "OPENAI_COMPATIBLE_MODEL",
    ]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OPENAI_CODEX_ACCESS_TOKEN", "codex-token")

    assert GeoAgentConfig().provider == "openai-codex"


def test_litellm_can_be_selected_from_environment(monkeypatch) -> None:
    """Verify that LiteLLM environment variables select LiteLLM by default."""
    for key in [
        "OPENAI_API_KEY",
        "OPENAI_CODEX_ACCESS_TOKEN",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OLLAMA_HOST",
        "USE_OLLAMA",
        "VLLM_BASE_URL",
        "VLLM_MODEL_ID",
        "OPENROUTER_API_KEY",
        "OPENROUTER_MODEL",
        "OPENROUTER_BASE_URL",
        "REQUESTY_API_KEY",
        "OPENAI_COMPATIBLE_BASE_URL",
        "OPENAI_COMPATIBLE_MODEL",
    ]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("LITELLM_BASE_URL", "https://litellm.example.test")

    assert GeoAgentConfig().provider == "litellm"


def test_openrouter_can_be_selected_from_environment(monkeypatch) -> None:
    """Verify that OpenRouter environment variables select OpenRouter."""
    for key in [
        "OPENAI_API_KEY",
        "OPENAI_CODEX_ACCESS_TOKEN",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OLLAMA_HOST",
        "USE_OLLAMA",
        "LITELLM_API_KEY",
        "LITELLM_MODEL",
        "LITELLM_BASE_URL",
        "VLLM_BASE_URL",
        "VLLM_MODEL_ID",
        "OPENAI_COMPATIBLE_BASE_URL",
        "OPENAI_COMPATIBLE_MODEL",
    ]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    assert GeoAgentConfig().provider == "openrouter"


def test_requesty_can_be_selected_from_environment(monkeypatch) -> None:
    """Verify that the Requesty API key selects Requesty."""
    for key in [
        "OPENAI_API_KEY",
        "OPENAI_CODEX_ACCESS_TOKEN",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OLLAMA_HOST",
        "USE_OLLAMA",
        "LITELLM_API_KEY",
        "LITELLM_MODEL",
        "LITELLM_BASE_URL",
        "OPENROUTER_API_KEY",
        "VLLM_BASE_URL",
        "VLLM_MODEL_ID",
        "OPENAI_COMPATIBLE_BASE_URL",
        "OPENAI_COMPATIBLE_MODEL",
    ]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("REQUESTY_API_KEY", "test-key")

    assert GeoAgentConfig().provider == "requesty"


def test_vllm_can_be_selected_from_environment(monkeypatch) -> None:
    """Verify that vLLM environment variables select vLLM by default."""
    for key in [
        "OPENAI_API_KEY",
        "OPENAI_CODEX_ACCESS_TOKEN",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OLLAMA_HOST",
        "USE_OLLAMA",
        "LITELLM_API_KEY",
        "LITELLM_MODEL",
        "LITELLM_BASE_URL",
        "OPENROUTER_API_KEY",
        "OPENROUTER_MODEL",
        "OPENROUTER_BASE_URL",
        "REQUESTY_API_KEY",
        "OPENAI_COMPATIBLE_BASE_URL",
        "OPENAI_COMPATIBLE_MODEL",
    ]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("VLLM_BASE_URL", "http://localhost:8000/v1")

    assert GeoAgentConfig().provider == "vllm"


def test_resolve_openai_codex_model(monkeypatch) -> None:
    """Verify OpenAI Codex resolves to the Responses model."""
    fake_model = _install_fake_openai_responses_model(monkeypatch)
    monkeypatch.setenv("OPENAI_CODEX_ACCESS_TOKEN", "codex-token")
    monkeypatch.setenv("OPENAI_CODEX_ACCOUNT_ID", "account-123")

    model = resolve_model(
        GeoAgentConfig(
            provider="openai-codex",
            model="gpt-5.5",
            temperature=0.1,
            max_tokens=2048,
        )
    )

    assert isinstance(model, fake_model)
    assert model.kwargs == {
        "client_args": {
            "api_key": "codex-token",
            "base_url": "https://chatgpt.com/backend-api/codex",
            "default_headers": {
                "User-Agent": "codex-cli",
                "ChatGPT-Account-Id": "account-123",
            },
        },
        "model_id": "gpt-5.5",
        "params": {},
    }


def test_resolve_openai_codex_uses_stored_login(monkeypatch, tmp_path) -> None:
    """Verify stored Codex OAuth tokens are loaded for Python sessions."""
    fake_model = _install_fake_openai_responses_model(monkeypatch)
    token_file = tmp_path / "codex.json"
    token_file.write_text(
        (
            '{"access_token": "stored-token", "account_id": "account-456", '
            '"expires_at": 4102444800}'
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("OPENAI_CODEX_ACCESS_TOKEN", raising=False)
    monkeypatch.setenv("GEOAGENT_CODEX_TOKEN_FILE", str(token_file))

    model = resolve_model(GeoAgentConfig(provider="openai-codex", model="gpt-5.5"))

    assert isinstance(model, fake_model)
    assert model.kwargs["client_args"]["api_key"] == "stored-token"
    assert (
        model.kwargs["client_args"]["default_headers"]["ChatGPT-Account-Id"]
        == "account-456"
    )


def test_openai_codex_requires_token(monkeypatch) -> None:
    """Verify missing Codex OAuth token gives a clear error."""
    _install_fake_openai_responses_model(monkeypatch)
    monkeypatch.delenv("OPENAI_CODEX_ACCESS_TOKEN", raising=False)
    monkeypatch.setenv("GEOAGENT_CODEX_TOKEN_FILE", "/tmp/geoagent-missing-codex.json")

    with pytest.raises(ValueError, match="ChatGPT OAuth access token"):
        resolve_model(GeoAgentConfig(provider="openai-codex"))


def test_resolve_gemini_auto_omits_max_output_tokens(monkeypatch) -> None:
    """Verify Gemini auto mode leaves max output tokens to the provider."""

    class FakeGeminiModel:
        """Capture Gemini constructor arguments."""

        def __init__(self, **kwargs):
            self.kwargs = kwargs

    module = types.ModuleType("strands.models.gemini")
    module.GeminiModel = FakeGeminiModel
    monkeypatch.setitem(sys.modules, "strands", types.ModuleType("strands"))
    monkeypatch.setitem(
        sys.modules,
        "strands.models",
        types.ModuleType("strands.models"),
    )
    monkeypatch.setitem(sys.modules, "strands.models.gemini", module)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    model = resolve_model(
        GeoAgentConfig(
            provider="gemini",
            model="gemini-3.1-pro-preview",
            temperature=0,
        )
    )

    assert isinstance(model, FakeGeminiModel)
    assert model.kwargs == {
        "client_args": {"api_key": "test-key"},
        "model_id": "gemini-3.1-pro-preview",
        "params": {"temperature": 0},
    }


def test_resolve_gemini_preserves_explicit_token_limit(monkeypatch) -> None:
    """Verify explicit Gemini token limits are preserved."""

    class FakeGeminiModel:
        """Capture Gemini constructor arguments."""

        def __init__(self, **kwargs):
            self.kwargs = kwargs

    module = types.ModuleType("strands.models.gemini")
    module.GeminiModel = FakeGeminiModel
    monkeypatch.setitem(sys.modules, "strands", types.ModuleType("strands"))
    monkeypatch.setitem(
        sys.modules,
        "strands.models",
        types.ModuleType("strands.models"),
    )
    monkeypatch.setitem(sys.modules, "strands.models.gemini", module)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    model = resolve_model(
        GeoAgentConfig(
            provider="gemini",
            model="gemini-3.1-pro-preview",
            max_tokens=16384,
        )
    )

    assert model.kwargs["params"]["max_output_tokens"] == 16384


def test_resolve_litellm_model(monkeypatch) -> None:
    """Verify that LiteLLM config resolves to the Strands LiteLLM model."""

    class FakeLiteLLMModel:
        """Capture LiteLLM constructor arguments."""

        def __init__(self, **kwargs):
            self.kwargs = kwargs

    module = types.ModuleType("strands.models.litellm")
    module.LiteLLMModel = FakeLiteLLMModel
    monkeypatch.setitem(sys.modules, "strands", types.ModuleType("strands"))
    monkeypatch.setitem(
        sys.modules,
        "strands.models",
        types.ModuleType("strands.models"),
    )
    monkeypatch.setitem(sys.modules, "strands.models.litellm", module)
    monkeypatch.setenv("LITELLM_API_KEY", "test-key")
    monkeypatch.setenv("LITELLM_BASE_URL", "https://litellm.example.test")

    model = resolve_model(
        GeoAgentConfig(
            provider="litellm",
            model="anthropic/claude-3-7-sonnet-20250219",
            temperature=0.2,
            max_tokens=1024,
        )
    )

    assert isinstance(model, FakeLiteLLMModel)
    assert model.kwargs == {
        "client_args": {
            "api_key": "test-key",
            "base_url": "https://litellm.example.test",
        },
        "model_id": "anthropic/claude-3-7-sonnet-20250219",
        "params": {"temperature": 0.2, "max_tokens": 1024},
    }


def test_resolve_openrouter_model(monkeypatch) -> None:
    """Verify OpenRouter resolves through the OpenAI-compatible model."""
    fake_model = _install_fake_openai_model(monkeypatch)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://openrouter.example.test/v1")

    model = resolve_model(
        GeoAgentConfig(
            provider="openrouter",
            model="qwen/qwen3-32b",
            temperature=0.2,
            max_tokens=1024,
        )
    )

    assert isinstance(model, fake_model)
    assert model.kwargs == {
        "client_args": {
            "api_key": "test-key",
            "base_url": "https://openrouter.example.test/v1",
        },
        "model_id": "qwen/qwen3-32b",
        "params": {"temperature": 0.2, "max_tokens": 1024},
    }


def test_resolve_openrouter_requires_api_key(monkeypatch) -> None:
    """Verify OpenRouter reports a clear error without an API key."""
    _install_fake_openai_model(monkeypatch)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    with pytest.raises(ValueError, match="OpenRouter provider requires an API key"):
        resolve_model(GeoAgentConfig(provider="openrouter"))


def test_resolve_requesty_model(monkeypatch) -> None:
    """Verify Requesty resolves through the OpenAI-compatible model."""
    fake_model = _install_fake_openai_model(monkeypatch)
    monkeypatch.setenv("REQUESTY_API_KEY", "test-key")
    monkeypatch.setenv("REQUESTY_BASE_URL", "https://requesty.example.test/v1")

    model = resolve_model(
        GeoAgentConfig(
            provider="requesty",
            model="anthropic/claude-sonnet-4-5",
            temperature=0.2,
            max_tokens=1024,
        )
    )

    assert isinstance(model, fake_model)
    assert model.kwargs == {
        "client_args": {
            "api_key": "test-key",
            "base_url": "https://requesty.example.test/v1",
        },
        "model_id": "anthropic/claude-sonnet-4-5",
        "params": {"temperature": 0.2, "max_tokens": 1024},
    }


def test_resolve_requesty_uses_default_base_url(monkeypatch) -> None:
    """Verify Requesty falls back to the public router URL and default model."""
    fake_model = _install_fake_openai_model(monkeypatch)
    monkeypatch.setenv("REQUESTY_API_KEY", "test-key")
    monkeypatch.delenv("REQUESTY_BASE_URL", raising=False)
    monkeypatch.delenv("REQUESTY_MODEL", raising=False)

    model = resolve_model(GeoAgentConfig(provider="requesty"))

    assert isinstance(model, fake_model)
    assert model.kwargs["client_args"]["base_url"] == "https://router.requesty.ai/v1"
    assert model.kwargs["model_id"] == "openai/gpt-4o-mini"


def test_resolve_requesty_requires_api_key(monkeypatch) -> None:
    """Verify Requesty reports a clear error without an API key."""
    _install_fake_openai_model(monkeypatch)
    monkeypatch.delenv("REQUESTY_API_KEY", raising=False)

    with pytest.raises(ValueError, match="Requesty provider requires an API key"):
        resolve_model(GeoAgentConfig(provider="requesty"))


def test_resolve_vllm_model(monkeypatch) -> None:
    """Verify that vLLM config resolves to the Strands vLLM model."""

    class FakeVLLMModel:
        """Capture vLLM constructor arguments."""

        def __init__(self, **kwargs):
            self.kwargs = kwargs

    module = types.ModuleType("strands_vllm")
    module.VLLMModel = FakeVLLMModel
    monkeypatch.setitem(sys.modules, "strands_vllm", module)
    monkeypatch.setenv("VLLM_API_KEY", "test-key")
    monkeypatch.setenv("VLLM_BASE_URL", "http://localhost:8000/v1")

    model = resolve_model(
        GeoAgentConfig(
            provider="vllm",
            model="Qwen/Qwen3-4B",
            temperature=0.2,
            max_tokens=1024,
        )
    )

    assert isinstance(model, FakeVLLMModel)
    assert model.kwargs == {
        "base_url": "http://localhost:8000/v1",
        "model_id": "Qwen/Qwen3-4B",
        "api_key": "test-key",
        "params": {"temperature": 0.2, "max_tokens": 1024},
    }


def test_resolve_vllm_requires_model_id(monkeypatch) -> None:
    """Verify vLLM reports a clear error without a model id."""

    class FakeVLLMModel:
        """Unused fake vLLM model."""

    module = types.ModuleType("strands_vllm")
    module.VLLMModel = FakeVLLMModel
    monkeypatch.setitem(sys.modules, "strands_vllm", module)
    monkeypatch.delenv("VLLM_MODEL_ID", raising=False)

    with pytest.raises(ValueError, match="vLLM provider requires a model id"):
        resolve_model(GeoAgentConfig(provider="vllm"))


def test_openai_compatible_config_is_valid() -> None:
    """Verify that a generic OpenAI-compatible server is an accepted provider."""
    cfg = GeoAgentConfig(
        provider="openai-compatible",
        model="qwen3-8b",
        openai_compatible_base_url="http://localhost:8000/v1",
    )

    assert cfg.provider == "openai-compatible"
    assert cfg.model == "qwen3-8b"
    assert cfg.openai_compatible_base_url == "http://localhost:8000/v1"


def test_openai_compatible_can_be_selected_from_environment(monkeypatch) -> None:
    """Verify a generic base URL selects the openai-compatible provider."""
    for key in [
        "OPENAI_API_KEY",
        "OPENAI_CODEX_ACCESS_TOKEN",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OLLAMA_HOST",
        "USE_OLLAMA",
        "LITELLM_API_KEY",
        "LITELLM_MODEL",
        "LITELLM_BASE_URL",
        "OPENROUTER_API_KEY",
        "OPENROUTER_MODEL",
        "OPENROUTER_BASE_URL",
        "REQUESTY_API_KEY",
        "VLLM_BASE_URL",
        "VLLM_MODEL_ID",
    ]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://localhost:8000/v1")

    assert GeoAgentConfig().provider == "openai-compatible"


def test_resolve_openai_compatible_model(monkeypatch) -> None:
    """Verify a generic endpoint resolves to the OpenAI chat completions model."""
    fake_model = _install_fake_openai_model(monkeypatch)
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "local-key")

    model = resolve_model(
        GeoAgentConfig(
            provider="openai-compatible",
            model="qwen3-8b",
            openai_compatible_base_url="http://localhost:8000/v1",
            temperature=0.3,
            max_tokens=512,
        )
    )

    assert isinstance(model, fake_model)
    assert model.kwargs == {
        "client_args": {
            "base_url": "http://localhost:8000/v1",
            "api_key": "local-key",
        },
        "model_id": "qwen3-8b",
        "params": {"temperature": 0.3, "max_tokens": 512},
    }


def test_resolve_openai_compatible_defaults_api_key(monkeypatch) -> None:
    """Verify keyless local servers still get a non-empty placeholder key."""
    _install_fake_openai_model(monkeypatch)
    monkeypatch.delenv("OPENAI_COMPATIBLE_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://localhost:1234/v1")
    monkeypatch.setenv("OPENAI_COMPATIBLE_MODEL", "local-model")

    model = resolve_model(GeoAgentConfig(provider="openai-compatible"))

    assert model.kwargs["client_args"]["api_key"] == "EMPTY"
    assert model.kwargs["client_args"]["base_url"] == "http://localhost:1234/v1"
    assert model.kwargs["model_id"] == "local-model"


def test_resolve_openai_compatible_requires_base_url(monkeypatch) -> None:
    """Verify a missing base URL reports a clear, actionable error."""
    _install_fake_openai_model(monkeypatch)
    monkeypatch.delenv("OPENAI_COMPATIBLE_BASE_URL", raising=False)

    with pytest.raises(ValueError, match="requires the base URL"):
        resolve_model(GeoAgentConfig(provider="openai-compatible", model="qwen3-8b"))


def test_resolve_openai_compatible_requires_model_id(monkeypatch) -> None:
    """Verify a missing model id reports a clear, actionable error."""
    _install_fake_openai_model(monkeypatch)
    monkeypatch.delenv("OPENAI_COMPATIBLE_MODEL", raising=False)
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://localhost:8000/v1")

    with pytest.raises(ValueError, match="requires a model id"):
        resolve_model(GeoAgentConfig(provider="openai-compatible"))


def test_openai_codex_reports_openai_version_requirement(monkeypatch) -> None:
    """Verify an unimportable Responses API explains the openai>=2.0 upgrade."""
    monkeypatch.setitem(sys.modules, "strands", types.ModuleType("strands"))
    monkeypatch.setitem(
        sys.modules,
        "strands.models",
        types.ModuleType("strands.models"),
    )
    # A module without OpenAIResponsesModel makes the `from ... import` raise
    # ImportError, the same failure mode as an installed openai 1.x.
    monkeypatch.setitem(
        sys.modules,
        "strands.models.openai_responses",
        types.ModuleType("strands.models.openai_responses"),
    )
    monkeypatch.setenv("OPENAI_CODEX_ACCESS_TOKEN", "codex-token")

    with pytest.raises(ImportError, match=r"requires the openai package"):
        resolve_model(GeoAgentConfig(provider="openai-codex", model="gpt-5.5"))


def _install_fake_strands_model(monkeypatch, module_name: str, class_name: str):
    """Install a fake Strands model class that records constructor kwargs.

    Args:
        monkeypatch: The pytest monkeypatch fixture.
        module_name: Module under ``strands.models`` to fake, e.g. ``anthropic``.
        class_name: Model class name exposed by that module.

    Returns:
        The fake model class.
    """
    fake_cls = type(
        class_name,
        (),
        {"__init__": lambda self, **kwargs: setattr(self, "kwargs", kwargs)},
    )
    module = types.ModuleType(f"strands.models.{module_name}")
    setattr(module, class_name, fake_cls)
    monkeypatch.setitem(sys.modules, "strands", types.ModuleType("strands"))
    monkeypatch.setitem(
        sys.modules, "strands.models", types.ModuleType("strands.models")
    )
    monkeypatch.setitem(sys.modules, f"strands.models.{module_name}", module)
    return fake_cls


@pytest.mark.parametrize(
    ("model_id", "rejects"),
    [
        ("claude-opus-5-5", True),
        ("claude-opus-5", True),
        ("claude-opus-4-8", True),
        ("claude-opus-4-7", True),
        ("claude-sonnet-5-5", True),
        ("claude-sonnet-5", True),
        ("claude-haiku-5-5", True),
        ("claude-fable-5-2", True),
        ("claude-mythos-5-2", True),
        ("us.anthropic.claude-opus-4-7-v1:0", True),
        ("anthropic/claude-opus-4.7", True),
        ("anthropic/claude-sonnet-5-5", True),
        ("claude-opus-4-6", False),
        ("claude-sonnet-4-6", False),
        ("claude-haiku-4-5", False),
        ("claude-sonnet-4-20250514", False),
        ("claude-opus-4-1-20250805", False),
        ("anthropic.claude-sonnet-4-5-20250929-v1:0", False),
        ("us.anthropic.claude-sonnet-4-6", False),
        ("anthropic/claude-3-7-sonnet-20250219", False),
        ("gpt-4o", False),
        ("qwen/qwen3-32b", False),
    ],
)
def test_claude_rejects_sampling_params(model_id: str, rejects: bool) -> None:
    """Verify which Claude model ids must not receive a temperature."""
    assert _claude_rejects_sampling_params(model_id) is rejects


@pytest.mark.parametrize(
    ("model_id", "expected_params"),
    [
        ("claude-opus-5-5", {}),
        ("claude-sonnet-4-6", {"temperature": 0.2}),
    ],
)
def test_resolve_anthropic_temperature(monkeypatch, model_id, expected_params) -> None:
    """Verify the anthropic provider omits temperature for newer Claude models."""
    fake_cls = _install_fake_strands_model(monkeypatch, "anthropic", "AnthropicModel")

    model = resolve_model(
        GeoAgentConfig(provider="anthropic", model=model_id, temperature=0.2)
    )

    assert isinstance(model, fake_cls)
    assert model.kwargs["model_id"] == model_id
    assert model.kwargs["params"] == expected_params


@pytest.mark.parametrize(
    ("model_id", "expected_config"),
    [
        ("us.anthropic.claude-opus-4-7-v1:0", {"max_tokens": 1024}),
        ("us.anthropic.claude-sonnet-4-6", {"temperature": 0.2, "max_tokens": 1024}),
        (
            "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123",
            {"max_tokens": 1024},
        ),
        (
            "arn:aws:bedrock:us-east-1:123456789012:inference-profile/"
            "us.anthropic.claude-sonnet-4-6",
            {"temperature": 0.2, "max_tokens": 1024},
        ),
    ],
)
def test_resolve_bedrock_temperature(monkeypatch, model_id, expected_config) -> None:
    """Verify the bedrock provider omits temperature for newer Claude models."""
    fake_cls = _install_fake_strands_model(monkeypatch, "bedrock", "BedrockModel")

    model = resolve_model(
        GeoAgentConfig(
            provider="bedrock", model=model_id, temperature=0.2, max_tokens=1024
        )
    )

    assert isinstance(model, fake_cls)
    # BedrockModel takes inference settings as top-level config, not ``params``.
    assert model.kwargs == {"model_id": model_id, **expected_config}


def test_resolve_openrouter_claude_omits_temperature(monkeypatch) -> None:
    """Verify proxy providers omit temperature for newer Claude models."""
    _install_fake_openai_model(monkeypatch)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    model = resolve_model(
        GeoAgentConfig(
            provider="openrouter", model="anthropic/claude-opus-4.7", temperature=0.2
        )
    )

    assert "temperature" not in model.kwargs["params"]
