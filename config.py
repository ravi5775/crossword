"""Central configuration, constants, persona specs, and secret sanitization."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from dotenv import load_dotenv

REPO_ROOT: Final[Path] = Path(__file__).resolve().parent
load_dotenv(REPO_ROOT / ".env")

CACHE_DIR: Final[Path] = REPO_ROOT / "cache"
NEWS_CACHE_DIR: Final[Path] = CACHE_DIR / "news"
LLM_CACHE_DIR: Final[Path] = CACHE_DIR / "llm"
LLM_USAGE_PATH: Final[Path] = CACHE_DIR / "llm_usage.json"
OUTPUTS_DIR: Final[Path] = REPO_ROOT / "outputs"
ROUNDS_DIR: Final[Path] = OUTPUTS_DIR / "rounds"
PLAYS_DIR: Final[Path] = OUTPUTS_DIR / "plays"
PLAYBOOK_PATH: Final[Path] = REPO_ROOT / "playbook.json"

GRID_SIZE: Final[int] = 9
WORD_COUNT: Final[int] = 8
MIN_WORD_LEN: Final[int] = 3
MAX_WORD_LEN: Final[int] = 9
TARGET_SOLVE_MIN: Final[int] = 5
TARGET_SOLVE_MAX: Final[int] = 6
TARGET_SOLVE_MID: Final[float] = 5.5

TOPICS: Final[tuple[str, ...]] = ("sports", "entertainment", "current_affairs")
VALID_SCHEMA_TOPICS: Final[tuple[str, ...]] = (
    "sports",
    "entertainment",
    "current_affairs",
    "other",
)

# Default schedule dates from the assignment blueprint.
DEFAULT_TRAIN_DATES: Final[tuple[str, ...]] = (
    "2026-12-21",
    "2026-12-22",
    "2026-12-23",
    "2026-12-28",
    "2026-12-29",
)
DEFAULT_FINAL_DATES: Final[tuple[str, ...]] = (
    "2026-12-30",
    "2026-12-31",
    "2027-01-01",
)


@dataclass(frozen=True)
class PersonaSpec:
    name: str
    label: str
    own_topic: str
    miss_limit: int
    description: str


PERSONAS: Final[tuple[PersonaSpec, ...]] = (
    PersonaSpec(
        name="sports_fan",
        label="Sports fan",
        own_topic="sports",
        miss_limit=3,
        description="Follows cricket, football, and other sports in depth; skims only headlines elsewhere.",
    ),
    PersonaSpec(
        name="entertainment_fan",
        label="Entertainment fan",
        own_topic="entertainment",
        miss_limit=4,
        description="Follows films, music, and celebrities in depth; skims only headlines elsewhere.",
    ),
    PersonaSpec(
        name="current_affairs_fan",
        label="Current affairs fan",
        own_topic="current_affairs",
        miss_limit=6,
        description="Follows politics, business, and tech in depth; skims only headlines elsewhere.",
    ),
)

PERSONA_BY_NAME: Final[dict[str, PersonaSpec]] = {p.name: p for p in PERSONAS}
PERSONA_NAMES: Final[tuple[str, ...]] = tuple(p.name for p in PERSONAS)

# Strict bounds enforced on all learner-proposed playbook mutations.
NUMERIC_BOUNDS: Final[dict[str, tuple[float, float]]] = {
    "min_per_topic": (0, 3),
    "max_per_topic": (2, 5),
    "min_headline_answers": (0, 8),
    "max_words_per_article": (1, 3),
    "answer_length_min": (3, 5),
    "answer_length_max": (6, 9),
    "min_body_frequency": (1, 5),
    "prefer_proper_nouns_ratio": (0.0, 1.0),
    "beam_width": (100, 1000),
}
INT_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "min_per_topic",
        "max_per_topic",
        "min_headline_answers",
        "max_words_per_article",
        "answer_length_min",
        "answer_length_max",
        "min_body_frequency",
        "beam_width",
    }
)
DIFFICULTY_BOUNDS: Final[tuple[int, int]] = (1, 5)
TOPIC_TARGET_BOUNDS: Final[tuple[int, int]] = (1, 5)
MAX_CLUE_RULES: Final[int] = 8
MAX_WORD_NOTES: Final[int] = 6
MAX_RULE_CHARS: Final[int] = 160
MAX_FAILURE_NOTES_PER_PERSONA: Final[int] = 6

# Environment-backed settings (read dynamically so tests can monkeypatch env).
def get_gemini_api_key() -> str:
    return os.getenv("GEMINI_API_KEY", "").strip()


def get_guardian_api_key() -> str:
    return os.getenv("GUARDIAN_API_KEY", "").strip()


def get_worker_model() -> str:
    return os.getenv("GEMINI_WORKER_MODEL", "gemini-3.5-flash-lite").strip()


def get_reflect_model() -> str:
    return os.getenv("GEMINI_REFLECT_MODEL", "gemini-3.8-flash").strip()


def get_env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(1, int(raw))
    except ValueError:
        return default


_SECRET_QUERY_RE: Final[re.Pattern[str]] = re.compile(
    r"((?:api[-_]?key|key|token)=)([^&\s'\"]+)", re.IGNORECASE
)


def sanitize_secrets(text: str) -> str:
    """Strip API keys and key query parameters from logs, errors, and filenames."""
    out = _SECRET_QUERY_RE.sub(r"\1REDACTED", text)
    for secret in (get_gemini_api_key(), get_guardian_api_key()):
        if secret and len(secret) >= 6:
            out = out.replace(secret, "REDACTED")
    return out


def ensure_dirs() -> None:
    for path in (NEWS_CACHE_DIR, LLM_CACHE_DIR, OUTPUTS_DIR, ROUNDS_DIR, PLAYS_DIR):
        path.mkdir(parents=True, exist_ok=True)
