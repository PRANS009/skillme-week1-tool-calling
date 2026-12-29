"""Gemini client and explicit, bounded tool-calling orchestration."""
from collections.abc import Callable
import time
from typing import Any

from google.genai.errors import APIError

from .config import get_settings
from .schemas import ORDER_STATUS_TOOL_SCHEMA, TOOL_DESCRIPTION, TOOL_NAME
from .tools import lookup_order_status

MAX_GENERATION_ATTEMPTS = 3
RETRY_BASE_DELAY_SECONDS = 1
RETRYABLE_API_ERROR_CODES = {408, 429, 500, 502, 503, 504}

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


class GeminiToolCallingAssistant:
    """Runs one user turn and returns final text plus observable tool results."""
    def __init__(self, client: Any | None = None, model_name: str | None = None,
                 tool_registry: dict[str, Callable[..., dict]] | None = None,
                 max_tool_rounds: int = 3):
        settings = get_settings()
        if client is None:
            if not settings.gemini_api_key:
                raise RuntimeError("GEMINI_API_KEY is missing. Add it to your .env file.")
            from google import genai  # Import only when a live client is required.
            client = genai.Client(api_key=settings.gemini_api_key)
        self.client = client
        self.model_name = model_name or settings.model_name
        self.tool_registry = tool_registry or {TOOL_NAME: lookup_order_status}
        self.max_tool_rounds = max(1, max_tool_rounds)
        self.tool = _build_tool()

    def _generate_content(self, contents: list[Any]) -> Any:
        for attempt in range(MAX_GENERATION_ATTEMPTS):
            try:
                return self.client.models.generate_content(
                    model=self.model_name,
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

    def ask(self, message: str) -> dict[str, Any]:
        prompt = message.strip()
        if not prompt:
            return {"text": "Please enter a message.", "tool_results": []}

        contents: list[Any] = [{"role": "user", "parts": [{"text": prompt}]}]
        tool_results: list[dict[str, Any]] = []
        for _round in range(self.max_tool_rounds):
            response = self._generate_content(contents)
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
                args = dict(call.args or {})
                if name not in self.tool_registry:
                    result = {"success": False, "error": "Unknown tool"}
                elif set(args) != {"order_id"} or not isinstance(args.get("order_id"), str):
                    result = {"success": False, "error": "Invalid tool arguments"}
                else:
                    try:
                        result = self.tool_registry[name](**args)
                    except (TypeError, ValueError):
                        result = {"success": False, "error": "Invalid tool arguments"}
                tool_results.append({"name": name, "arguments": args, "result": result})
                response_parts.append({"function_response": {"name": name, "response": {"result": result}}})
            contents.append({"role": "tool", "parts": response_parts})

        return {
            "text": "I couldn't complete that request because the tool-call limit was reached. Please try again.",
            "tool_results": tool_results,
        }
