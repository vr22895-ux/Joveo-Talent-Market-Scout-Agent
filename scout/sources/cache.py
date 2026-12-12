"""Disk cache for Adzuna responses and persisted two-tier live API call budget."""

from pathlib import Path
import shelve
from typing import Any


DEFAULT_CACHE_DIR = Path(".cache/adzuna")


class DiskCache:
    """Shelve-backed response cache keyed by every parameter that changes Adzuna results."""

    def __init__(self, cache_dir: str | Path = DEFAULT_CACHE_DIR) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._db_path = str(self.cache_dir / "responses")

    @staticmethod
    def cache_key(
        query: str,
        location: str,
        country: str,
        page: int,
        max_days_old: int,
        results_per_page: int,
    ) -> str:
        """Build a canonical key so whitespace/case variants share cache hits but wider dates miss."""
        norm_query = query.strip().lower()
        norm_location = location.strip().lower()
        norm_country = country.strip().lower()
        return f"{norm_query}|{norm_location}|{norm_country}|{page}|{max_days_old}|{results_per_page}"

    def get(self, key: str) -> list[dict[str, Any]] | None:
        """Return cached raw postings for key, or None on cache miss."""
        # Open/close per call to avoid Windows file locks and flush writes immediately.
        with shelve.open(self._db_path) as db:
            return db.get(key)

    def set(self, key: str, response: list[dict[str, Any]]) -> None:
        """Persist raw Adzuna postings under key."""
        with shelve.open(self._db_path) as db:
            db[key] = response


class CallBudget:
    """Tracks per-run (in-memory) and lifetime (disk-persisted) live Adzuna API calls."""

    _TOTAL_KEY = "total_calls"

    def __init__(
        self,
        run_cap: int,
        total_limit: int,
        cache_dir: str | Path = DEFAULT_CACHE_DIR,
    ) -> None:
        self.run_cap = run_cap
        self.total_limit = total_limit
        self.run_calls = 0
        self.reason = ""
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._db_path = str(self.cache_dir / "budget")

    @property
    def total_calls(self) -> int:
        """Read the persisted lifetime live-call count from disk."""
        with shelve.open(self._db_path) as db:
            return int(db.get(self._TOTAL_KEY, 0))

    def try_spend(self) -> bool:
        """Spend one live call if both caps allow it; otherwise set reason and return False."""
        if self.run_calls >= self.run_cap:
            self.reason = "per-run cap"
            return False

        with shelve.open(self._db_path) as db:
            total = int(db.get(self._TOTAL_KEY, 0))
            if total >= self.total_limit:
                self.reason = "total limit"
                return False
            db[self._TOTAL_KEY] = total + 1

        self.run_calls += 1
        self.reason = ""
        return True
