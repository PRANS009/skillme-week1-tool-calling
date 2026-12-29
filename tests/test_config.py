from app.config import get_settings


def test_settings_load_configurable_fallback_model(monkeypatch):
    monkeypatch.setenv("MODEL_NAME", "primary-test-model")
    monkeypatch.setenv("FALLBACK_MODEL_NAME", "fallback-test-model")

    settings = get_settings()

    assert settings.model_name == "primary-test-model"
    assert settings.fallback_model_name == "fallback-test-model"


def test_blank_fallback_model_disables_model_failover(monkeypatch):
    monkeypatch.setenv("FALLBACK_MODEL_NAME", "")

    assert get_settings().fallback_model_name is None


def test_settings_default_fallback_model_is_configured(monkeypatch):
    monkeypatch.delenv("FALLBACK_MODEL_NAME", raising=False)

    assert get_settings().fallback_model_name == "gemini-3.6-flash"
