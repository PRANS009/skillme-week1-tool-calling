from unittest.mock import Mock, patch

from google.genai.errors import APIError

from app.main import main


@patch("app.main.get_settings", return_value=Mock(model_name="gemini-3.8-flash"))
@patch("app.main.GeminiToolCallingAssistant")
def test_main_reports_retry_exhaustion_without_exposing_provider_details(
    assistant_class, _get_settings, capsys
):
    assistant = assistant_class.return_value
    assistant.ask.side_effect = APIError(
        503, {"error": {"message": "private provider response"}}
    )

    with patch("builtins.input", side_effect=["Where is order A123?", "exit"]):
        main()

    output = capsys.readouterr().out
    assert "temporarily unavailable (HTTP 503) after retries" in output
    assert "private provider response" not in output
