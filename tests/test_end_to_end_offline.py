"""Full offline end-to-end test of 5-round loop, final generation, comparison, and leak test."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import pytest

import run as run_mod
from config import sanitize_secrets
from creator import (
    CandidateBatch,
    CandidateItem,
    ClueBatch,
    ClueItem,
    FactCheckBatch,
    FactCheckItem,
)
from learner import ProposedChange, ReflectionResult
from news import Article, NewsStore, _is_usable_article
from player import PlayerGuessItem, PlayerTurnResponse
from validator import validate_puzzle_file

TOPIC_WORDS = {
    "sports": [
        "ARSENAL", "STRIKER", "WICKET", "BOWLER", "CAPTAIN", "PENALTY", "ASHES",
        "STADIUM", "TROPHY", "CRICKET", "UMPIRE", "INNINGS", "CORNER", "MEDAL", "DERBY",
    ],
    "entertainment": [
        "ALBUM", "SINGER", "ACTOR", "TRAILER", "CINEMA", "STUDIO", "OSCARS",
        "DRAMA", "COMEDY", "CONCERT", "GUITAR", "LYRICS", "SCRIPT", "SEQUEL", "SERIES",
    ],
    "current_affairs": [
        "SENATE", "TARIFF", "BUDGET", "MERGER", "SUMMIT", "VOTERS", "BANKER",
        "MARKET", "POLICY", "REFORM", "EXPORT", "CARBON", "ROBOTS", "PROFIT", "GROWTH",
    ],
}


def _make_news_store(news_date: str) -> NewsStore:
    articles: list[Article] = []
    for topic, words in TOPIC_WORDS.items():
        for i in range(5):
            chunk = words[i * 3 : i * 3 + 3]
            hl = f"{chunk[0].title()} makes headline in {topic.replace('_', ' ')} report {news_date}"
            body = (
                f"The {news_date} {topic} dispatch #{i} highlights {chunk[0]}, {chunk[1]}, and {chunk[2]}. "
                f"Correspondents covering {topic} article {i} noted {chunk[1]} and {chunk[2]} shaped outcomes. "
                + " ".join(
                    f"Unique {topic} note {i}-{k} verifies record {news_date}-{chunk[0]}."
                    for k in range(6)
                )
            )
            articles.append(
                Article(
                    id=f"{topic}/{news_date}/a{i}",
                    topic=topic,
                    section_id=topic,
                    headline=hl,
                    body_text=body,
                    url=f"https://example.com/{topic}/{news_date}/{i}",
                    published_date=news_date,
                )
            )
    return NewsStore(news_date, articles)


class OfflineFakeLLM:
    """Deterministic fake StructuredLLM mimicking extraction, clues, fact-check, play, reflection."""

    def __init__(self, stores_by_date: dict[str, NewsStore]) -> None:
        self.stores = stores_by_date
        self.bypass_cache = False
        self.answer_lookup: dict[str, str] = {}
        self.stats = type("Stats", (), {"live_calls": 0, "cache_hits": 0, "input_tokens": 0, "output_tokens": 0})()

    async def generate_json(
        self,
        *,
        model,
        system_instruction,
        prompt,
        schema,
        temperature=0.0,
        max_output_tokens=4096,
        purpose="",
    ):
        self.stats.live_calls += 1

        if schema is CandidateBatch:
            m_date = re.search(r"NEWS DATE:\s*(\d{4}-\d{2}-\d{2})", prompt)
            m_topic = re.search(r"TOPIC:\s*(\w+)", prompt)
            assert m_date and m_topic
            nd, topic = m_date.group(1), m_topic.group(1)
            words = TOPIC_WORDS[topic]
            items = []
            for idx, w in enumerate(words):
                art_id = f"{topic}/{nd}/a{idx // 3}"
                items.append(
                    CandidateItem(
                        answer=w,
                        article_id=art_id,
                        supporting_sentence=f"The {nd} report highlights {w}.",
                    )
                )
            return CandidateBatch(candidates=items)

        if schema is ClueBatch:
            start = prompt.index("<clue_inputs>\n") + len("<clue_inputs>\n")
            end = prompt.index("\n</clue_inputs>")
            entries = json.loads(prompt[start:end])
            clues = []
            for e in entries:
                # Store mapping strictly by clue text without leaking the answer word!
                clue_text = (
                    f"Key {e['topic'].replace('_', ' ')} term of {e['length']} letters "
                    f"(slot {e['word_id']}, difficulty {e['target_difficulty']}, hl={e['in_headline']})"
                )
                clues.append(ClueItem(word_id=e["word_id"], clue=clue_text))
                self.answer_lookup[clue_text] = e["answer"]
            return ClueBatch(clues=clues)

        if schema is FactCheckBatch:
            start = prompt.index("<check_items>\n") + len("<check_items>\n")
            end = prompt.index("\n</check_items>")
            entries = json.loads(prompt[start:end])
            return FactCheckBatch(
                checks=[
                    FactCheckItem(
                        word_id=e["word_id"],
                        supported=True,
                        leak_detected=False,
                        headline_fair=True,
                    )
                    for e in entries
                ]
            )

        if schema is PlayerTurnResponse:
            start = prompt.index("<clues>\n") + len("<clues>\n")
            end = prompt.index("\n</clues>")
            clues = json.loads(prompt[start:end])
            # Solve first 5 clues cleanly in turn 1, leave rest blank.
            guesses = []
            for idx, c in enumerate(clues):
                if "NONE — leak-measurement run" in prompt:
                    guesses.append(PlayerGuessItem(word_id=c["id"], guess="", confidence=0.0))
                elif idx < 5:
                    guesses.append(
                        PlayerGuessItem(
                            word_id=c["id"],
                            guess=self.answer_lookup[c["clue"]],
                            confidence=0.95 - idx * 0.05,
                        )
                    )
                else:
                    guesses.append(PlayerGuessItem(word_id=c["id"], guess="", confidence=0.0))
            return PlayerTurnResponse(guesses=guesses)

        if schema is ReflectionResult:
            return ReflectionResult(
                diagnosis="All personas hit target band; test nudging headline answers.",
                persona_notes=[],
                changes=[
                    ProposedChange(
                        field="min_headline_answers",
                        action="set",
                        numeric_value=5,
                        reason="Headline words support quick entry.",
                        expected_effect="Maintain 5-6 solves across personas.",
                    )
                ],
            )

        raise AssertionError(f"Unexpected schema {schema}")


def test_guardian_filter_drops_live_opinion_wrong_date_and_short() -> None:
    base = {
        "type": "article",
        "sectionId": "sport",
        "id": "sport/2026/dec/30/match",
        "webPublicationDate": "2026-12-30T10:00:00Z",
        "webUrl": "https://www.theguardian.com/sport/2026/dec/30/match",
        "fields": {"headline": "Striker seals win", "bodyText": "A" * 400, "liveBloggingNow": "false"},
    }
    ok, art = _is_usable_article(base, "2026-12-30")
    assert ok and art is not None

    # Wrong date
    assert not _is_usable_article(base, "2026-12-29")[0]
    # Live blog
    live = {**base, "fields": {**base["fields"], "liveBloggingNow": "true"}}
    assert not _is_usable_article(live, "2026-12-30")[0]
    # Opinion
    opinion = {**base, "sectionId": "commentisfree"}
    assert not _is_usable_article(opinion, "2026-12-30")[0]
    # Too short
    short = {**base, "fields": {**base["fields"], "bodyText": "Too short"}}
    assert not _is_usable_article(short, "2026-12-30")[0]
    # Crossword article
    cw = {**base, "fields": {**base["fields"], "headline": "Cryptic crossword No 29000"}}
    assert not _is_usable_article(cw, "2026-12-30")[0]


def test_secret_sanitization() -> None:
    raw = "Error calling https://content.guardianapis.com/search?api-key=supersecret123&page=1"
    cleaned = sanitize_secrets(raw)
    assert "supersecret123" not in cleaned
    assert "REDACTED" in cleaned


def test_full_offline_five_round_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    train_dates = ["2026-12-21", "2026-12-22", "2026-12-23", "2026-12-28", "2026-12-29"]
    final_dates = ["2026-12-30", "2026-12-31", "2027-01-01"]
    all_stores = {d: _make_news_store(d) for d in train_dates + final_dates}

    # Redirect all output paths into tmp_path so the repo stays clean!
    out_dir = tmp_path / "outputs"
    rounds_dir = out_dir / "rounds"
    plays_dir = out_dir / "plays"
    pb_path = tmp_path / "playbook.json"
    pb_path.write_text(Path(run_mod.PLAYBOOK_PATH).read_text(encoding="utf-8"), encoding="utf-8")

    monkeypatch.setattr(run_mod, "OUTPUTS_DIR", out_dir)
    monkeypatch.setattr(run_mod, "ROUNDS_DIR", rounds_dir)
    monkeypatch.setattr(run_mod, "PLAYS_DIR", plays_dir)
    monkeypatch.setattr(run_mod, "PLAYBOOK_PATH", pb_path)
    monkeypatch.setattr(run_mod, "INITIAL_PLAYBOOK_OUT", out_dir / "initial_playbook.json")
    monkeypatch.setattr(run_mod, "FINAL_PLAYBOOK_OUT", out_dir / "final_playbook.json")
    monkeypatch.setattr(run_mod, "IMPROVEMENT_LOG_JSON", out_dir / "improvement_log.json")
    monkeypatch.setattr(run_mod, "IMPROVEMENT_LOG_MD", out_dir / "improvement_log.md")
    monkeypatch.setattr(run_mod, "LOOP_STATE_PATH", out_dir / "loop_state.json")
    monkeypatch.setattr(run_mod, "COMPARISON_JSON", out_dir / "comparison_report.json")
    monkeypatch.setattr(run_mod, "COMPARISON_MD", out_dir / "comparison_report.md")
    monkeypatch.setattr(run_mod, "LEAK_TEST_JSON", out_dir / "leak_test.json")
    monkeypatch.setattr(run_mod, "ensure_dirs", lambda: [d.mkdir(parents=True, exist_ok=True) for d in (out_dir, rounds_dir, plays_dir)])
    monkeypatch.setattr(run_mod, "fetch_day_news", lambda d, articles_per_topic=10: all_stores[d])

    llm = OfflineFakeLLM(all_stores)

    async def _run_all():
        res = await run_mod.run_learning_loop(llm, train_dates, reset=True)
        final_paths = await run_mod.run_final_puzzles(llm, final_dates)
        comp = await run_mod.run_comparison(llm, final_dates, repeats=3)
        leak = await run_mod.run_leak_test(llm, final_paths)
        return res, final_paths, comp, leak

    res, final_paths, comp, leak = asyncio.run(_run_all())

    assert len(res["entries"]) == 5
    assert res["entries"][0]["ab_decision"] == "baseline"
    assert all(e["ab_decision"] in ("accepted", "rolled_back", "no_new_proposal") for e in res["entries"][1:])
    assert (out_dir / "improvement_log.md").exists()

    assert len(final_paths) == 3
    for p in final_paths:
        assert validate_puzzle_file(p, require_plays=True) == []

    assert comp["total_persona_slots"] == 9
    assert len(comp["runs"]) == 18  # 3 days x 2 creators x 3 repeats
    assert all(r["avg_no_reading_solves"] == 0.0 for r in leak["results"])
