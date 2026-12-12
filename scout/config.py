"""Environment settings, pipeline constants, and country-to-currency lookup."""

from pydantic_settings import BaseSettings, SettingsConfigDict

# Pipeline limits and thresholds kept in one place so every heuristic is auditable and easy to tune.
TAG_BATCH_SIZE = 30
BROADEN_MAX = 2
MIN_RELEVANT = 10
TARGET_COUNT = 50
MAX_TOOL_ROUNDS = 2
ADZUNA_PAGE_SIZE = 50
HOURS_PER_YEAR = 2080
MIN_POSTINGS_HIGH = 30
MIN_POSTINGS_MED = 10

# Local currency lookup by Adzuna country code (avoids LLM guesses and live FX APIs).
COUNTRY_CURRENCY: dict[str, str] = {
    "us": "USD",
    "gb": "GBP",
    "in": "INR",
    "au": "AUD",
    "ca": "CAD",
    "de": "EUR",
    "fr": "EUR",
    "sg": "SGD",
}


class Settings(BaseSettings):
    """Typed configuration loaded from .env and process environment variables."""

    # Ignore unrelated env vars in the user's shell or .env instead of crashing on extra keys.
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    GEMINI_API_KEY: str = ""
    # Intentionally has no hard-coded model default; callers must set it in .env.
    GEMINI_MODEL: str = ""
    ADZUNA_APP_ID: str = ""
    ADZUNA_APP_KEY: str = ""

    SCOUT_LOG_LEVEL: str = "INFO"
    LIVE_CALL_CAP: int = 5
    # Keeps ~8 of the 25 free Adzuna calls in reserve for the live interview walkthrough.
    LIVE_CALL_TOTAL_LIMIT: int = 17
    COMPETITIVE_EMPLOYER_THRESHOLD: int = 10
    COMPETITIVE_RECENCY_SHARE: float = 0.3

    def require_gemini(self) -> tuple[str, str]:
        """Validate Gemini settings at call time so --help and offline pytest work without .env."""
        missing: list[str] = []
        if not self.GEMINI_API_KEY.strip():
            missing.append("GEMINI_API_KEY")
        if not self.GEMINI_MODEL.strip():
            missing.append("GEMINI_MODEL")
        if missing:
            names = ", ".join(missing)
            raise ValueError(
                f"Missing required Gemini configuration: {names}. "
                "Set them in your .env file (see .env.example)."
            )
        return self.GEMINI_API_KEY.strip(), self.GEMINI_MODEL.strip()

    def require_adzuna(self) -> tuple[str, str]:
        """Validate Adzuna credentials only when a live network fetch is actually needed."""
        missing: list[str] = []
        if not self.ADZUNA_APP_ID.strip():
            missing.append("ADZUNA_APP_ID")
        if not self.ADZUNA_APP_KEY.strip():
            missing.append("ADZUNA_APP_KEY")
        if missing:
            names = ", ".join(missing)
            raise ValueError(
                f"Missing required Adzuna configuration: {names}. "
                "Set them in your .env file (see .env.example)."
            )
        return self.ADZUNA_APP_ID.strip(), self.ADZUNA_APP_KEY.strip()


def get_settings() -> Settings:
    """Return a fresh Settings instance so tests using monkeypatch see updated env vars."""
    return Settings()


def currency_for_country(country_code: str) -> str:
    """Return the local currency code for an Adzuna country code."""
    return COUNTRY_CURRENCY.get(country_code.strip().lower(), "UNKNOWN")
