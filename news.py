"""Guardian news fetching, filtering, disk caching, and O(1) dictionary indexing."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Final

import httpx

from config import (
    NEWS_CACHE_DIR,
    TOPICS,
    ensure_dirs,
    get_env_int,
    get_guardian_api_key,
    sanitize_secrets,
)

GUARDIAN_SEARCH_URL: Final[str] = "https://content.guardianapis.com/search"

TOPIC_SECTION_QUERIES: Final[dict[str, tuple[str, ...]]] = {
    "sports": ("sport|football",),
    "entertainment": ("film|music|tv-and-radio|stage|culture", "books|games"),
    "current_affairs": ("politics|business|technology", "world"),
}

EXCLUDED_SECTIONS: Final[frozenset[str]] = frozenset(
    {
        "commentisfree",
        "opinion",
        "crosswords",
        "membership",
        "help",
        "info",
        "theguardian",
    }
)

EXCLUDED_PATH_MARKERS: Final[tuple[str, ...]] = (
    "/live/",
    "/commentisfree/",
    "/opinion/",
    "/crosswords/",
    "/audio/",
    "/video/",
    "/gallery/",
    "/ng-interactive/",
)

EXCLUDED_HEADLINE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\b(?:live\s*blog|live\s+updates|as\s+it\s+happened|crossword|sudoku|"
    r"quiptic|cryptic|quick\s+puzzle|quiz\s+of\s+the|podcast|corrections\s+and\s+clarifications|"
    r"in\s+pictures|reader\s+callouts?|best\s+letters|obituary|obituaries)\b"
    r"|^\s*letters\s*:|\|\s*letters\s*$|\s[–—-]\s*live$)",
    re.IGNORECASE,
)

ALPHA_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z]+")
SENTENCE_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'‘“])")
DATE_RE: Final[re.Pattern[str]] = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_last_guardian_request_ts: float = 0.0


@dataclass(frozen=True)
class Article:
    id: str
    topic: str
    section_id: str
    headline: str
    body_text: str
    url: str
    published_date: str
    trail_text: str = ""


class NewsStore:
    """In-memory news store for a single day with O(1) dictionary lookups."""

    def __init__(self, news_date: str, articles: list[Article]) -> None:
        validate_date_str(news_date)
        self.news_date = news_date
        self.articles_by_id: dict[str, Article] = {}
        self.by_topic: dict[str, list[Article]] = {t: [] for t in TOPICS}
        self.word_to_articles: dict[str, set[str]] = {}
        self._body_counts: dict[tuple[str, str], int] = {}
        self._headline_words: dict[str, set[str]] = {}

        for article in articles:
            if article.published_date != news_date:
                continue
            if article.id in self.articles_by_id:
                continue
            self.articles_by_id[article.id] = article
            self.by_topic.setdefault(article.topic, []).append(article)

            headline_tokens = {tok.upper() for tok in ALPHA_TOKEN_RE.findall(article.headline)}
            self._headline_words[article.id] = headline_tokens
            for tok in headline_tokens:
                self.word_to_articles.setdefault(tok, set()).add(article.id)

            for tok in ALPHA_TOKEN_RE.findall(article.body_text):
                up = tok.upper()
                self.word_to_articles.setdefault(up, set()).add(article.id)
                key = (article.id, up)
                self._body_counts[key] = self._body_counts.get(key, 0) + 1

    @property
    def articles(self) -> list[Article]:
        return list(self.articles_by_id.values())

    def get_article(self, article_id: str) -> Article | None:
        return self.articles_by_id.get(article_id)

    def articles_containing(self, word: str) -> set[str]:
        return set(self.word_to_articles.get(word.upper(), set()))

    def word_features(self, word: str, article_id: str) -> tuple[bool, int]:
        """Return (in_headline, body_count) for an exact whole-word A-Z token."""
        up = word.upper()
        in_headline = up in self._headline_words.get(article_id, set())
        body_count = self._body_counts.get((article_id, up), 0)
        return in_headline, body_count

    def word_exists_in_article(self, word: str, article_id: str) -> bool:
        in_headline, body_count = self.word_features(word, article_id)
        return in_headline or body_count > 0

    def find_supporting_sentence(
        self,
        word: str,
        article_id: str,
        preferred: str = "",
    ) -> str:
        """Return a verbatim sentence from the article containing `word`."""
        article = self.articles_by_id[article_id]
        word_re = re.compile(rf"\b{re.escape(word)}\b", re.IGNORECASE)

        if preferred:
            cleaned = " ".join(preferred.split())
            if word_re.search(cleaned) and (
                cleaned in " ".join(article.headline.split())
                or cleaned in " ".join(article.body_text.split())
            ):
                return cleaned[:420]

        if word_re.search(article.headline):
            return " ".join(article.headline.split())[:420]

        normalized_body = " ".join(article.body_text.split())
        sentences = SENTENCE_SPLIT_RE.split(normalized_body)
        matching = [s.strip() for s in sentences if word_re.search(s)]
        if matching:
            # Prefer concise, informative sentences between 50 and 260 chars.
            matching.sort(key=lambda s: abs(len(s) - 140))
            return matching[0][:420]

        # Fallback window around the first occurrence if punctuation didn't split cleanly.
        m = word_re.search(normalized_body)
        if m:
            start = max(0, m.start() - 120)
            end = min(len(normalized_body), m.end() + 140)
            return normalized_body[start:end].strip()
        return article.headline[:420]

    def format_topic_articles_for_extraction(
        self,
        topic: str,
        max_body_chars: int = 3500,
    ) -> str:
        """Serialize a topic's articles for creator candidate extraction."""
        chunks: list[str] = []
        for idx, art in enumerate(self.by_topic.get(topic, []), start=1):
            body = art.body_text.strip()
            if len(body) > max_body_chars:
                body = body[:max_body_chars].rsplit(" ", 1)[0] + " ..."
            chunks.append(
                f"ARTICLE {idx}\n"
                f"id: {art.id}\n"
                f"headline: {art.headline}\n"
                f"published_date: {art.published_date}\n"
                f"body: {body}"
            )
        return "\n\n---\n\n".join(chunks)

    def format_persona_reading(
        self,
        own_topic: str,
        max_body_chars: int = 5000,
    ) -> str:
        """Build the strict reading packet for one persona.

        Full article text ONLY for `own_topic`; headline ONLY for every other topic.
        """
        full_sections: list[str] = []
        headline_lines: list[str] = []

        for art in self.articles:
            if art.topic == own_topic:
                body = " ".join(art.body_text.split())
                if len(body) > max_body_chars:
                    body = body[:max_body_chars].rsplit(" ", 1)[0] + " ..."
                full_sections.append(
                    f"[FULL ARTICLE] Headline: {art.headline}\nBody: {body}"
                )
            else:
                headline_lines.append(f"- {art.headline}")

        parts: list[str] = []
        parts.append("FULL ARTICLES (your beat):")
        parts.append("\n\n".join(full_sections) if full_sections else "(None)")
        parts.append("\nHEADLINES ONLY (other beats - no full articles read):")
        parts.append("\n".join(headline_lines) if headline_lines else "(None)")
        return "\n".join(parts)

    def to_cache_dict(self) -> dict:
        return {
            "news_date": self.news_date,
            "articles": [asdict(a) for a in self.articles],
        }

    @classmethod
    def from_cache_dict(cls, data: dict) -> NewsStore:
        articles = [Article(**item) for item in data.get("articles", [])]
        return cls(news_date=data["news_date"], articles=articles)


def validate_date_str(news_date: str) -> None:
    if not DATE_RE.fullmatch(news_date):
        raise ValueError(f"Invalid news date '{news_date}': expected YYYY-MM-DD")
    date.fromisoformat(news_date)


def _cache_path(news_date: str) -> Path:
    validate_date_str(news_date)
    return NEWS_CACHE_DIR / f"{news_date}.json"


def _throttle_guardian() -> None:
    global _last_guardian_request_ts
    rpm = get_env_int("GUARDIAN_RPM", 30)
    min_interval = 60.0 / max(1, rpm)
    now = time.monotonic()
    wait = min_interval - (now - _last_guardian_request_ts)
    if wait > 0:
        time.sleep(wait)
    _last_guardian_request_ts = time.monotonic()


def _is_usable_article(raw: dict, news_date: str) -> tuple[bool, Article | None]:
    if raw.get("type") != "article":
        return False, None

    pub_date = str(raw.get("webPublicationDate", ""))[:10]
    if pub_date != news_date:
        return False, None

    section_id = str(raw.get("sectionId", "")).lower()
    if section_id in EXCLUDED_SECTIONS:
        return False, None

    art_id = str(raw.get("id", "")).strip()
    url = str(raw.get("webUrl", "")).strip()
    lower_id_url = f"{art_id} {url}".lower()
    if any(marker in lower_id_url for marker in EXCLUDED_PATH_MARKERS):
        return False, None

    fields = raw.get("fields") or {}
    if str(fields.get("liveBloggingNow", "")).lower() == "true":
        return False, None

    headline = str(fields.get("headline") or raw.get("webTitle") or "").strip()
    body_text = str(fields.get("bodyText") or "").strip()
    trail_text = str(fields.get("trailText") or "").strip()

    if not headline or not url or not art_id:
        return False, None
    if EXCLUDED_HEADLINE_RE.search(headline):
        return False, None
    if len(body_text) < 250:
        return False, None

    return True, Article(
        id=art_id,
        topic="",
        section_id=section_id,
        headline=headline,
        body_text=body_text,
        url=url,
        published_date=pub_date,
        trail_text=trail_text,
    )


def _select_diverse_articles(candidates: list[Article], limit: int) -> list[Article]:
    """Select up to `limit` articles balancing sections and preferring readable length."""
    if len(candidates) <= limit:
        return candidates

    # Prefer articles around 1,200 - 5,500 chars (informative without dominating token budgets).
    def rank_key(art: Article) -> tuple[int, int]:
        length = len(art.body_text)
        ideal_dist = abs(length - 3000)
        too_huge = 1 if length > 10000 else 0
        return (too_huge, ideal_dist)

    by_section: dict[str, list[Article]] = {}
    for art in sorted(candidates, key=rank_key):
        by_section.setdefault(art.section_id, []).append(art)

    chosen: list[Article] = []
    section_names = sorted(by_section.keys())
    while len(chosen) < limit:
        added_any = False
        for sec in section_names:
            bucket = by_section[sec]
            if bucket and len(chosen) < limit:
                chosen.append(bucket.pop(0))
                added_any = True
        if not added_any:
            break
    return chosen


def load_cached_news(news_date: str) -> NewsStore | None:
    path = _cache_path(news_date)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return NewsStore.from_cache_dict(data)


def save_cached_news(store: NewsStore) -> Path:
    ensure_dirs()
    path = _cache_path(store.news_date)
    path.write_text(
        json.dumps(store.to_cache_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def fetch_day_news(
    news_date: str,
    articles_per_topic: int = 10,
    force_refresh: bool = False,
) -> NewsStore:
    """Fetch one day of Guardian news (cached on disk by date) and return a NewsStore."""
    validate_date_str(news_date)
    if not force_refresh:
        cached = load_cached_news(news_date)
        if cached is not None and len(cached.articles) > 0:
            return cached

    api_key = get_guardian_api_key()
    if not api_key:
        raise RuntimeError(
            "GUARDIAN_API_KEY is not set. Add it to .env (see .env.example)."
        )

    seen_ids: set[str] = set()
    seen_headlines: set[str] = set()
    all_articles: list[Article] = []

    with httpx.Client(timeout=30.0) as client:
        for topic in TOPICS:
            topic_pool: list[Article] = []
            for section_expr in TOPIC_SECTION_QUERIES[topic]:
                if len(topic_pool) >= articles_per_topic * 2:
                    break
                params = {
                    "api-key": api_key,
                    "from-date": news_date,
                    "to-date": news_date,
                    "section": section_expr,
                    "type": "article",
                    "order-by": "relevance",
                    "page-size": 50,
                    "show-fields": "headline,bodyText,liveBloggingNow,trailText",
                }
                _throttle_guardian()
                try:
                    resp = client.get(GUARDIAN_SEARCH_URL, params=params)
                    resp.raise_for_status()
                except httpx.HTTPError as exc:
                    raise RuntimeError(
                        f"Guardian API request failed for {news_date}/{topic}: "
                        f"{sanitize_secrets(str(exc))}"
                    ) from None

                payload = resp.json()
                results = (payload.get("response") or {}).get("results") or []
                for raw in results:
                    ok, art = _is_usable_article(raw, news_date)
                    if not ok or art is None:
                        continue
                    norm_hl = re.sub(r"\W+", "", art.headline.lower())
                    if art.id in seen_ids or norm_hl in seen_headlines:
                        continue
                    tagged = Article(
                        id=art.id,
                        topic=topic,
                        section_id=art.section_id,
                        headline=art.headline,
                        body_text=art.body_text,
                        url=art.url,
                        published_date=art.published_date,
                        trail_text=art.trail_text,
                    )
                    seen_ids.add(tagged.id)
                    seen_headlines.add(norm_hl)
                    topic_pool.append(tagged)

            selected = _select_diverse_articles(topic_pool, articles_per_topic)
            all_articles.extend(selected)

    store = NewsStore(news_date=news_date, articles=all_articles)
    save_cached_news(store)
    return store
