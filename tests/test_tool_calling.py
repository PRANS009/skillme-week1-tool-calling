from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from google.genai.errors import APIError

from app.llm_client import GeminiToolCallingAssistant
from app.tools import lookup_order_status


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
    order_lookup = Mock(wraps=lookup_order_status)
    assistant = GeminiToolCallingAssistant(
        client=client,
        model_name="test-model",
        tool_registry={"lookup_order_status": order_lookup},
    )
    result = assistant.ask("Where is order A123?")
    assert result["text"] == "Order A123 is shipped."
    assert len(result["tool_results"]) == 1
    assert result["tool_results"][0]["result"]["status"] == "Shipped"
    order_lookup.assert_called_once_with(order_id="A123")
    first_request = client.models.generate_content.call_args_list[0]
    assert first_request.kwargs["model"] == "test-model"
    assert first_request.kwargs["contents"][0]["parts"][0]["text"] == (
        "Where is order A123?"
    )
    assert first_request.kwargs["config"]["tools"][0]["function_declarations"][0][
        "name"
    ] == "lookup_order_status"
    tool_response = client.models.generate_content.call_args_list[1].kwargs["contents"][-1]
    assert tool_response["parts"][0]["function_response"]["response"]["result"] == (
        result["tool_results"][0]["result"]
    )
    assert client.models.generate_content.call_count == 2


def test_unknown_order_result_is_returned_to_model_and_user():
    client = Mock()
    client.models.generate_content.side_effect = [
        _response(calls=[("lookup_order_status", {"order_id": "A999"})]),
        _response(text="I couldn't find order A999 in the sample records."),
    ]

    result = GeminiToolCallingAssistant(client=client).ask("Where is order A999?")

    assert result["tool_results"][0]["result"] == {
        "success": False,
        "order_id": "A999",
        "error": "Order not found",
    }
    assert result["text"] == "I couldn't find order A999 in the sample records."
    sent_tool_result = client.models.generate_content.call_args_list[1].kwargs["contents"][-1]
    assert sent_tool_result["parts"][0]["function_response"]["response"]["result"] == (
        result["tool_results"][0]["result"]
    )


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


@patch("app.llm_client.time.sleep")
def test_transient_api_error_retries_with_exponential_backoff(sleep):
    client = Mock()
    client.models.generate_content.side_effect = [
        APIError(503, {"error": {"message": "Unavailable"}}),
        _response(text="Hello!"),
    ]

    result = GeminiToolCallingAssistant(client=client).ask("Hello")

    assert result["text"] == "Hello!"
    assert client.models.generate_content.call_count == 2
    sleep.assert_called_once_with(1)


@patch("app.llm_client.time.sleep")
def test_non_transient_api_error_is_not_retried(sleep):
    client = Mock()
    client.models.generate_content.side_effect = APIError(
        400, {"error": {"message": "Invalid request"}}
    )

    with pytest.raises(APIError) as exc_info:
        GeminiToolCallingAssistant(client=client).ask("Hello")

    assert exc_info.value.code == 400
    client.models.generate_content.assert_called_once()
    sleep.assert_not_called()


@patch("app.llm_client.time.sleep")
def test_transient_api_error_propagates_after_max_attempts(sleep):
    client = Mock()
    error = APIError(503, {"error": {"message": "Unavailable"}})
    client.models.generate_content.side_effect = error

    with pytest.raises(APIError) as exc_info:
        GeminiToolCallingAssistant(client=client).ask("Hello")

    assert exc_info.value is error
    assert client.models.generate_content.call_count == 3
    assert [call.args[0] for call in sleep.call_args_list] == [1, 2]
