from types import SimpleNamespace
from unittest.mock import Mock

from app.llm_client import GeminiToolCallingAssistant


def _response(text=None, calls=None):
    call_objects = [SimpleNamespace(name=n, args=a) for n, a in (calls or [])]
    return SimpleNamespace(
        text=text,
        function_calls=call_objects,
        candidates=[SimpleNamespace(content=SimpleNamespace(role="model", parts=[]))],
    )


def test_mocked_tool_call_then_final_response():
    client = Mock()
    client.models.generate_content.side_effect = [
        _response(calls=[("lookup_order_status", {"order_id": "A123"})]),
        _response(text="Order A123 is shipped."),
    ]
    assistant = GeminiToolCallingAssistant(client=client, model_name="test-model")
    result = assistant.ask("Where is order A123?")
    assert result["text"] == "Order A123 is shipped."
    assert len(result["tool_results"]) == 1
    assert result["tool_results"][0]["result"]["status"] == "Shipped"
    assert client.models.generate_content.call_count == 2


def test_ordinary_message_does_not_call_tool():
    client = Mock()
    client.models.generate_content.return_value = _response(text="Hello! How can I help?")
    result = GeminiToolCallingAssistant(client=client).ask("Hello")
    assert result["text"].startswith("Hello")
    assert result["tool_results"] == []
    assert client.models.generate_content.call_count == 1


def test_unknown_tool_is_rejected_safely():
    client = Mock()
    client.models.generate_content.side_effect = [
        _response(calls=[("delete_everything", {})]),
        _response(text="That action is unavailable."),
    ]
    result = GeminiToolCallingAssistant(client=client).ask("Do something")
    assert result["tool_results"][0]["result"] == {"success": False, "error": "Unknown tool"}


def test_malformed_arguments_are_rejected():
    client = Mock()
    client.models.generate_content.side_effect = [
        _response(calls=[("lookup_order_status", {"order_id": 123})]),
        _response(text="I need a valid order ID."),
    ]
    result = GeminiToolCallingAssistant(client=client).ask("Check it")
    assert result["tool_results"][0]["result"]["error"] == "Invalid tool arguments"


def test_tool_loop_is_bounded():
    client = Mock()
    client.models.generate_content.return_value = _response(calls=[("lookup_order_status", {"order_id": "A123"})])
    result = GeminiToolCallingAssistant(client=client, max_tool_rounds=2).ask("Check A123")
    assert "tool-call limit" in result["text"]
    assert client.models.generate_content.call_count == 2


def test_empty_prompt_skips_api():
    client = Mock()
    result = GeminiToolCallingAssistant(client=client).ask("   ")
    assert result["tool_results"] == []
    client.models.generate_content.assert_not_called()
