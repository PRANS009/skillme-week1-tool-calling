"""Environment-backed application configuration."""
from dataclasses import dataclass
import os
from dotenv import load_dotenv

load_dotenv()

@dataclass(frozen=True)
class Settings:
    gemini_api_key: str | None
    model_name: str
    max_tool_rounds: int = 3


def get_settings() -> Settings:
    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
        model_name=os.getenv("MODEL_NAME", "gemini-3.8-flash"),
    )
