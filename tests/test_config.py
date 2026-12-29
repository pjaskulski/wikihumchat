from dataclasses import replace

import pytest

from config import ConfigurationError, Settings


def test_export_format_and_process_precedence_without_environment_mutation(tmp_path):
    path = tmp_path / ".env"
    path.write_text('export AI_TEST_KEY="local-secret"\nMODEL_TIMEOUT_SECONDS=10\n')
    process = {"AI_TEST_KEY": "process-secret", "MODEL_TIMEOUT_SECONDS": "25"}
    original = process.copy()
    settings = Settings.from_env(path, environ=process)
    assert settings.model_api_key == "process-secret"
    assert settings.model_timeout_seconds == 25
    assert process == original
    assert "process-secret" not in repr(settings)


def test_process_alias_takes_precedence_over_file_primary_key(tmp_path):
    path = tmp_path / ".env"
    path.write_text("MODEL_API_KEY=file-secret\n")
    settings = Settings.from_env(path, environ={"AI_TEST_KEY": "process-secret"})
    assert settings.model_api_key == "process-secret"


def test_canonical_key_takes_precedence_in_same_source(tmp_path):
    settings = Settings.from_env(tmp_path / "absent", environ={
        "MODEL_API_KEY": "primary-secret", "AI_TEST_KEY": "alias-secret",
    })
    assert settings.model_api_key == "primary-secret"


def test_missing_key_prevents_startup(tmp_path):
    with pytest.raises(ConfigurationError, match="MODEL_API_KEY"):
        Settings.from_env(tmp_path / "absent", environ={})


@pytest.mark.parametrize("name,value", [
    ("MODEL_TIMEOUT_SECONDS", "0"),
    ("MCP_TIMEOUT_SECONDS", "nan"),
    ("CHAT_TIMEOUT_SECONDS", "inf"),
    ("TOOL_MAX_ROUNDS", "1.5"),
    ("CHAT_MAX_MESSAGES", "-1"),
    ("CHAT_MAX_MESSAGES", "1"),
    ("REQUEST_MAX_BYTES", ""),
    ("MODEL_TEMPERATURE", "2.1"),
    ("MODEL_ENABLE_THINKING", "perhaps"),
    ("MODEL_SEND_CHAT_TEMPLATE_KWARGS", "perhaps"),
    ("MODEL_REASONING_EFFORT", "private-secret"),
    ("MODEL_NAME", " "),
    ("MODEL_BASE_URL", "https://user:private-secret@example.org/v1"),
    ("MCP_URL", "file:///tmp/private-secret"),
    ("MCP_URL", "https://example.org:invalid/private-secret"),
    ("WIKIHUM_BASE_URL", "https://user:private-secret@example.org"),
    ("APP_PUBLIC_URL", "https://example.org/subpath"),
    ("APP_PUBLIC_URL", "https://user:private-secret@example.org"),
    ("TRUSTED_PROXY_CIDRS", "not-a-network"),
    ("RATE_LIMIT_MAX_CLIENTS", "0"),
    ("TOOL_MAX_REPAIR_ATTEMPTS", "-1"),
])
def test_invalid_config_reports_field_without_value(tmp_path, name, value):
    with pytest.raises(ConfigurationError) as captured:
        Settings.from_env(tmp_path / "absent", environ={
            "AI_TEST_KEY": "api-secret", name: value,
        })
    assert name in str(captured.value)
    assert "private-secret" not in str(captured.value)
    assert "api-secret" not in str(captured.value)


def test_question_cannot_exceed_context_limit():
    with pytest.raises(ConfigurationError, match="CHAT_MAX_QUESTION_CHARS"):
        replace(Settings(model_api_key="secret"), chat_max_context_chars=100)


@pytest.mark.parametrize("effort", ["", "low", "medium", "xhigh"])
def test_reasoning_effort_from_env_with_process_precedence(tmp_path, effort):
    path = tmp_path / ".env"
    path.write_text('MODEL_API_KEY=test-key\nMODEL_REASONING_EFFORT=low\n')
    assert Settings.from_env(path, environ={}).model_reasoning_effort == "low"
    assert Settings.from_env(path, environ={"MODEL_REASONING_EFFORT": effort}).model_reasoning_effort == effort


def test_template_extension_compatibility_setting_uses_process_precedence(tmp_path):
    path = tmp_path / ".env"
    path.write_text("MODEL_API_KEY=test-key\nMODEL_SEND_CHAT_TEMPLATE_KWARGS=false\n")
    assert Settings.from_env(path, environ={}).model_send_chat_template_kwargs is False
    assert Settings.from_env(path, environ={
        "MODEL_SEND_CHAT_TEMPLATE_KWARGS": "true",
    }).model_send_chat_template_kwargs is True


def test_ollama_credentials_select_cloud_without_institutional_key(tmp_path):
    config = Settings.from_env(tmp_path / "absent", environ={
        "OLLAMA_API_KEY": "private-cloud-key", "OLLAMA_MODEL": "cloud-model",
    })
    assert config.provider == "ollama"
    assert config.active_model == "cloud-model"
    assert not config.model_api_key
    assert "private-cloud-key" not in repr(config)


@pytest.mark.parametrize("extra,field", [
    ({"OLLAMA_API_KEY": "private-cloud-key"}, "OLLAMA_MODEL"),
    ({"OLLAMA_MODEL": "cloud-model"}, "OLLAMA_API_KEY"),
    ({"MODEL_PROVIDER": "ollama"}, "OLLAMA_API_KEY"),
    ({"MODEL_PROVIDER": "unknown-provider"}, "MODEL_PROVIDER"),
])
def test_incomplete_cloud_config_does_not_silently_switch_to_old_server(tmp_path, extra, field):
    with pytest.raises(ConfigurationError) as error:
        Settings.from_env(tmp_path / "absent", environ={"AI_TEST_KEY": "private-old-key", **extra})
    assert field in str(error.value)
    assert "private" not in str(error.value)


def test_cloud_file_settings_and_explicit_provider_override(tmp_path):
    path = tmp_path / ".env"
    path.write_text("OLLAMA_API_KEY=file-key\nOLLAMA_MODEL=file-model\nAI_TEST_KEY=old-key\n")
    cloud = Settings.from_env(path, environ={"OLLAMA_API_KEY": "process-key", "OLLAMA_MODEL": "process-model"})
    assert cloud.provider == "ollama" and cloud.active_model == "process-model"
    assert cloud.ollama_api_key == "process-key"
    old = Settings.from_env(path, environ={"MODEL_PROVIDER": "chat_completions"})
    assert old.provider == "chat_completions" and old.model_api_key == "old-key"


@pytest.mark.parametrize("value,expected", [
    ("true", True), ("false", False), ("minimal", "minimal"), ("low", "low"),
    ("medium", "medium"), ("high", "high"), ("xhigh", "xhigh"),
])
def test_ollama_think_env_preserves_native_types_and_process_precedence(tmp_path, value, expected):
    path = tmp_path / ".env"
    path.write_text("OLLAMA_API_KEY=test-key\nOLLAMA_MODEL=test-model\nOLLAMA_THINK=medium\n")
    config = Settings.from_env(path, environ={"OLLAMA_THINK": value})
    assert config.ollama_think_value == expected
    assert type(config.ollama_think_value) is type(expected)
    assert Settings.from_env(path, environ={}).ollama_think_value == "medium"


@pytest.mark.parametrize("enabled", [False, True])
def test_empty_ollama_think_preserves_legacy_boolean_setting(enabled):
    config = Settings(ollama_api_key="test-key", ollama_model="test-model", model_enable_thinking=enabled)
    assert config.ollama_think_value is enabled


def test_explicit_ollama_level_takes_precedence_over_legacy_boolean():
    config = Settings(ollama_api_key="test-key", ollama_model="test-model",
                      model_enable_thinking=False, ollama_think="low")
    assert config.ollama_think_value == "low"


@pytest.mark.parametrize("invalid", ["private-value", "0", "1", "LOW", "null"])
def test_unsupported_ollama_think_is_rejected_without_echoing_value(tmp_path, invalid):
    with pytest.raises(ConfigurationError) as error:
        Settings.from_env(tmp_path / "absent", environ={
            "OLLAMA_API_KEY": "private-key", "OLLAMA_MODEL": "test-model", "OLLAMA_THINK": invalid,
        })
    assert "OLLAMA_THINK" in str(error.value)
    assert "private" not in str(error.value)
