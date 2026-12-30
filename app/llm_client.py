"""Gemini client and explicit, bounded tool-calling orchestration."""
from collections.abc import Callable, Mapping
from datetime import date
import logging
import re
import time
from typing import Any

from google.auth import exceptions as auth_exceptions
from google.genai import types
from google.genai.errors import APIError
import httpx2

from .config import get_settings
from .schemas import ORDER_STATUS_TOOL_SCHEMA, TOOL_DESCRIPTION, TOOL_NAME
from .tools import lookup_order_status

MAX_GENERATION_ATTEMPTS = 3
RETRY_BASE_DELAY_SECONDS = 1
REQUEST_TIMEOUT_MS = 30_000
RETRYABLE_API_ERROR_CODES = {408, 500, 502, 503, 504}
LOCAL_FALLBACK_API_ERROR_CODES = RETRYABLE_API_ERROR_CODES | {429}
TRANSIENT_TRANSPORT_ERRORS = (
    TimeoutError,
    ConnectionError,
    httpx2.TimeoutException,
    httpx2.ConnectError,
    auth_exceptions.TimeoutError,
    auth_exceptions.TransportError,
)
MODEL_REQUEST_ERRORS = (APIError, *TRANSIENT_TRANSPORT_ERRORS)
ORDER_LOOKUP_CUE = re.compile(
    r"\b(?:where|status|track(?:ing)?|shipment|delivery|lookup|look\s+up|check|arriv(?:e|al))\b",
    re.IGNORECASE,
)
ORDER_WORD = re.compile(r"\borders?\b", re.IGNORECASE)
ORDER_ID = re.compile(
    r"\b(?=[A-Za-z0-9-]{2,64}\b)(?=[A-Za-z0-9-]*\d)[A-Za-z][A-Za-z0-9-]*\b"
)
logger = logging.getLogger(__name__)

SYSTEM_INSTRUCTION = (
    "You are a helpful order-support assistant for a fictional demo store. "
    "For questions about a specific order, call lookup_order_status. "
    "Use only the returned tool data; never invent order records or delivery dates. "
    "If an order is not found, say so clearly. For unrelated greetings or general "
    "conversation, respond normally without calling the tool."
)


def _build_tool() -> dict[str, Any]:
    # The Google Gen AI SDK accepts JSON-compatible tool declarations.
    return {"function_declarations": [{
        "name": TOOL_NAME,
        "description": TOOL_DESCRIPTION,
        "parameters_json_schema": ORDER_STATUS_TOOL_SCHEMA,
    }]}


def _is_order_lookup_intent(message: str, order_id: str | None) -> bool:
    has_lookup_cue = ORDER_LOOKUP_CUE.search(message) is not None
    has_order_word = ORDER_WORD.search(message) is not None
    return bool(
        (order_id and (has_order_word or has_lookup_cue))
        or (has_order_word and has_lookup_cue)
    )


def _format_local_result(result: dict[str, Any]) -> str:
    order_id = result.get("order_id") or "that order"
    if result.get("success"):
        status = result.get("status")
        status_phrases = {
            "shipped": "has been shipped",
            "processing": "is being processed",
            "out for delivery": "is out for delivery",
            "delivered": "has been delivered",
            "packed": "has been packed",
        }
        status_phrase = status_phrases.get(
            str(status).casefold(), f"has status {status}"
        )
        text = f"Your order {order_id} {status_phrase}."
        delivery = result.get("estimated_delivery")
        if delivery:
            try:
                parsed_date = date.fromisoformat(delivery)
                delivery = f"{parsed_date:%B} {parsed_date.day}, {parsed_date.year}"
            except (TypeError, ValueError):
                pass
            text += f" Estimated delivery is {delivery}."
    elif result.get("error") == "Order not found":
        text = f"Order {order_id} was not found in the local sample records."
    elif result.get("error") == "Invalid order ID":
        text = "Please provide a valid order ID."
    else:
        text = "The local order lookup could not validate that request."
    return f"{text} Gemini is unavailable; this is the local lookup result."


def _redact_api_key(value: Any, api_key: str | None) -> str:
    text = repr(value)
    return text.replace(api_key, "[REDACTED]") if api_key else text


class GeminiToolCallingAssistant:
    """Runs one user turn and returns final text plus observable tool results."""
    def __init__(self, client: Any | None = None, model_name: str | None = None,
                 tool_registry: dict[str, Callable[..., dict]] | None = None,
                 max_tool_rounds: int = 3,
                 fallback_model_name: str | None = None):
        settings = get_settings()
        if client is None:
            if not settings.gemini_api_key:
                raise RuntimeError("GEMINI_API_KEY is missing. Add it to your .env file.")
            from google import genai  # Import only when a live client is required.
            client = genai.Client(
                api_key=settings.gemini_api_key,
                http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS),
            )
        self.client = client
        self.model_name = model_name or settings.model_name
        self.fallback_model_name = (
            fallback_model_name
            if fallback_model_name is not None
            else settings.fallback_model_name
        )
        self.tool_registry = tool_registry or {TOOL_NAME: lookup_order_status}
        self.max_tool_rounds = max(1, max_tool_rounds)
        self.tool = _build_tool()

    def _generate_content(self, contents: list[Any], model_name: str | None = None) -> Any:
        for attempt in range(MAX_GENERATION_ATTEMPTS):
            try:
                return self.client.models.generate_content(
                    model=model_name or self.model_name,
                    contents=contents,
                    config={
                        "system_instruction": SYSTEM_INSTRUCTION,
                        "tools": [self.tool],
                        "temperature": 0.2,
                    },
                )
            except APIError as exc:
                if (
                    exc.code not in RETRYABLE_API_ERROR_CODES
                    or attempt == MAX_GENERATION_ATTEMPTS - 1
                ):
                    raise
                time.sleep(RETRY_BASE_DELAY_SECONDS * (2 ** attempt))
            except TRANSIENT_TRANSPORT_ERRORS:
                if attempt == MAX_GENERATION_ATTEMPTS - 1:
                    raise
                time.sleep(RETRY_BASE_DELAY_SECONDS * (2 ** attempt))

    def _log_request_error(self, error: Exception) -> None:
        api_key = get_settings().gemini_api_key
        if isinstance(error, APIError):
            logger.error(
                "Gemini API request failed: exception_type=%s http_status=%s "
                "provider_error_code=%s message=%s response_details=%s",
                type(error).__name__,
                error.code,
                error.status,
                _redact_api_key(error.message, api_key),
                _redact_api_key(error.details, api_key),
            )
        else:
            logger.error(
                "Gemini transport request failed: exception_type=%s message=%s",
                type(error).__name__,
                _redact_api_key(str(error), api_key),
            )

    @staticmethod
    def _can_fail_over(error: Exception) -> bool:
        return (
            isinstance(error, TRANSIENT_TRANSPORT_ERRORS)
            or (
                isinstance(error, APIError)
                and error.code in LOCAL_FALLBACK_API_ERROR_CODES
            )
        )

    def _local_fallback(
        self, message: str, order_id: str | None, tool_results: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        if not _is_order_lookup_intent(message, order_id):
            return None

        valid_lookup_results = [
            item for item in tool_results
            if item["name"] == TOOL_NAME
            and item["result"].get("error") != "Invalid tool arguments"
        ]
        if valid_lookup_results:
            results = valid_lookup_results
            result = results[-1]["result"]
        else:
            result = lookup_order_status(order_id or "")
            results = [{
                "name": TOOL_NAME,
                "arguments": {"order_id": order_id or ""},
                "result": result,
            }]
        return {"text": _format_local_result(result), "tool_results": results}

    def ask(self, message: str) -> dict[str, Any]:
        prompt = message.strip()
        if not prompt:
            return {"text": "Please enter a message.", "tool_results": []}

        order_id_match = ORDER_ID.search(prompt)
        order_id = order_id_match.group(0) if order_id_match else None
        contents: list[Any] = [{"role": "user", "parts": [{"text": prompt}]}]
        tool_results: list[dict[str, Any]] = []
        active_model_name = self.model_name
        for _round in range(self.max_tool_rounds):
            try:
                response = self._generate_content(contents, active_model_name)
            except MODEL_REQUEST_ERRORS as exc:
                self._log_request_error(exc)
                if (
                    active_model_name == self.model_name
                    and self.fallback_model_name
                    and self.fallback_model_name != self.model_name
                    and self._can_fail_over(exc)
                ):
                    active_model_name = self.fallback_model_name
                    try:
                        response = self._generate_content(contents, active_model_name)
                    except MODEL_REQUEST_ERRORS as fallback_error:
                        self._log_request_error(fallback_error)
                        fallback = self._local_fallback(prompt, order_id, tool_results)
                        if fallback is not None:
                            return fallback
                        raise
                else:
                    fallback = self._local_fallback(prompt, order_id, tool_results)
                    if fallback is not None:
                        return fallback
                    raise
            calls = list(response.function_calls or [])
            if not calls:
                return {"text": response.text or "I couldn't generate a response. Please try again.",
                        "tool_results": tool_results}

            # Preserve the model's complete function-call turn for the follow-up request.
            candidate_content = response.candidates[0].content
            contents.append(candidate_content)
            response_parts = []
            for call in calls:
                name = call.name
                if name not in self.tool_registry:
                    args = {}
                    result = {"success": False, "error": "Unknown tool"}
                elif not isinstance(call.args, Mapping):
                    args = {}
                    result = {"success": False, "error": "Invalid tool arguments"}
                else:
                    args = dict(call.args)
                    if set(args) != {"order_id"} or not isinstance(args.get("order_id"), str):
                        result = {"success": False, "error": "Invalid tool arguments"}
                    else:
                        try:
                            result = self.tool_registry[name](**args)
                        except (TypeError, ValueError):
                            result = {"success": False, "error": "Invalid tool arguments"}
                tool_results.append({"name": name, "arguments": args, "result": result})
                response_parts.append(
                    types.Part.from_function_response(
                        name=name,
                        response={"result": result},
                    )
                )
            contents.append({"role": "user", "parts": response_parts})

        return {
            "text": "I couldn't complete that request because the tool-call limit was reached. Please try again.",
            "tool_results": tool_results,
        }
