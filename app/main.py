"""Interactive terminal interface."""
from google.genai.errors import APIError

from .config import get_settings
from .llm_client import (
    GeminiToolCallingAssistant,
    RETRYABLE_API_ERROR_CODES,
    TRANSIENT_TRANSPORT_ERRORS,
)

BANNER = """\n========================================\n       SKILLME AI TOOL-CALLING DEMO\n========================================\nAsk about a sample order, or say hello.\nType 'exit' or 'quit' to finish.\n"""


def main() -> None:
    print(BANNER)
    settings = get_settings()
    try:
        assistant = GeminiToolCallingAssistant(model_name=settings.model_name)
    except RuntimeError as exc:
        print(f"Configuration error: {exc}")
        print("Copy .env.example to .env and add your Gemini API key.")
        return

    while True:
        try:
            message = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not message:
            print("Please enter a message.")
            continue
        if message.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        try:
            result = assistant.ask(message)
            for item in result["tool_results"]:
                print(f"\n[Tool Called: {item['name']}]")
                print(f"[Tool Result: {item['result']}]")
            print(f"\nAssistant: {result['text']}")
        except APIError as exc:
            if exc.code == 429:
                print(
                    "\nAssistant: Gemini's quota or rate limit has been reached. "
                    "Please check your AI Studio limits and try again later."
                )
            elif exc.code in RETRYABLE_API_ERROR_CODES:
                print(
                    f"\nAssistant: Gemini is temporarily unavailable (HTTP {exc.code}) "
                    "after retries. Please try again shortly."
                )
            else:
                print(
                    f"\nAssistant: Gemini rejected the request (HTTP {exc.code}). "
                    "Check your API key and model name."
                )
        except TRANSIENT_TRANSPORT_ERRORS:
            print(
                "\nAssistant: Gemini timed out or could not be reached after retries. "
                "Please try again shortly."
            )


if __name__ == "__main__":
    main()
