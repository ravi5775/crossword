"""Tests for player isolation, miss limits, crossing retries, and deferred passes."""

from __future__ import annotations

import asyncio
import json

import pytest

from config import PERSONA_BY_NAME
from news import Article, NewsStore
from player import (
    PlayerGuessItem,
    PlayerTurnResponse,
    _assert_no_leaks,
    play_as_persona,
)


def _sample_news_store() -> NewsStore:
    articles = [
        Article(
            id="sport/1",
            topic="sports",
            section_id="sport",
            headline="Arsenal striker scores winner in derby",
            body_text=("Full sports body text mentioning WICKET and STRIKER repeatedly. " * 8).strip(),
            url="https://example.com/s1",
            published_date="2026-12-30",
        ),
        Article(
            id="film/1",
            topic="entertainment",
            section_id="film",
            headline="Space drama trailer breaks viewing record",
            body_text=("SECRET_ENT_BODY_TOKEN_XYZ appears strictly inside the entertainment body text. " * 8).strip(),
            url="https://example.com/e1",
            published_date="2026-12-30",
        ),
        Article(
            id="politics/1",
            topic="current_affairs",
            section_id="politics",
            headline="Bank merger clears regulator review",
            body_text=("SECRET_CA_BODY_TOKEN_ABC appears strictly inside the current affairs body text. " * 8).strip(),
            url="https://example.com/c1",
            published_date="2026-12-30",
        ),
    ]
    return NewsStore("2026-12-30", articles)


def _sample_puzzle() -> dict:
    # Exact PDF sample 9x9 grid with 8 connected words.
    grid = [
        "T#####W##",
        "R#####I##",
        "ALBUM#C##",
        "I#U#E#K#M",
        "L#D#D#E#E",
        "E#G#ACTOR",
        "R#E#L###G",
        "##T#####E",
        "###SINGER",
    ]
    specs = [
        ("1D", "down", 1, 1, "TRAILER", "entertainment"),
        ("2D", "down", 1, 7, "WICKET", "sports"),
        ("3A", "across", 3, 1, "ALBUM", "entertainment"),
        ("4D", "down", 3, 3, "BUDGET", "current_affairs"),
        ("5D", "down", 3, 5, "MEDAL", "sports"),
        ("6D", "down", 4, 9, "MERGER", "current_affairs"),
        ("7A", "across", 6, 5, "ACTOR", "entertainment"),
        ("8A", "across", 9, 4, "SINGER", "entertainment"),
    ]
    return {
        "puzzle_id": "test-1",
        "news_date": "2026-12-30",
        "grid": grid,
        "words": [
            {
                "id": wid,
                "direction": direction,
                "row": r,
                "col": c,
                "answer": ans,
                "clue": f"Clue for slot {wid}",
                "topic": topic,
                "source": {
                    "title": f"Headline {wid}",
                    "url": f"https://example.com/{wid}",
                    "published_date": "2026-12-30",
                },
            }
            for wid, direction, r, c, ans, topic in specs
        ],
    }


class ScriptedPlayerLLM:
    def __init__(self, script_fn) -> None:
        self.script_fn = script_fn
        self.calls: list[dict] = []

    async def generate_json(
        self,
        *,
        model,
        system_instruction,
        prompt,
        schema,
        temperature=0.0,
        max_output_tokens=1024,
        purpose="",
    ):
        assert temperature == 0.0
        self.calls.append({"model": model, "system": system_instruction, "prompt": prompt, "purpose": purpose})
        return self.script_fn(len(self.calls), prompt)


def test_persona_reading_isolation_and_no_forbidden_keys() -> None:
    store = _sample_news_store()
    reading = store.format_persona_reading("sports")
    assert "Full sports body text" in reading
    assert "Space drama trailer breaks viewing record" in reading
    assert "Bank merger clears regulator review" in reading
    assert "SECRET_ENT_BODY_TOKEN_XYZ" not in reading
    assert "SECRET_CA_BODY_TOKEN_ABC" not in reading

    with pytest.raises(AssertionError):
        _assert_no_leaks(
            [{"id": "1D", "answer": "TRAILER"}], reading, store, "sports", False
        )
    with pytest.raises(AssertionError):
        _assert_no_leaks(
            [{"id": "1D", "clue": "x"}],
            reading + " " + store.articles[1].body_text,
            store,
            "sports",
            False,
        )


def test_player_defers_empty_until_crossing_and_retries_only_with_new_letter() -> None:
    store = _sample_news_store()
    puzzle = _sample_puzzle()
    seen_eligible: list[list[str]] = []

    def script(turn: int, prompt: str) -> PlayerTurnResponse:
        # Extract clue JSON block between <clues>...</clues>.
        start = prompt.index("<clues>\n") + len("<clues>\n")
        end = prompt.index("\n</clues>")
        clues = json.loads(prompt[start:end])
        eligible = [c["id"] for c in clues]
        seen_eligible.append(eligible)
        by_id = {c["id"]: c["pattern"] for c in clues}

        if turn == 1:
            # Solve 3A (ALBUM) -> unlocks crossings on 1D (A at pos 3), 4D (B at pos 1), 5D (M at pos 1)!
            # Leave all others blank -> MUST be deferred so turn 2 sees the revealed letters.
            return PlayerTurnResponse(
                guesses=[
                    PlayerGuessItem(word_id="3A", guess="ALBUM", confidence=0.95),
                    *[
                        PlayerGuessItem(word_id=wid, guess="", confidence=0.0)
                        for wid in eligible
                        if wid != "3A"
                    ],
                ]
            )
        if turn == 2:
            # Only 1D, 4D, 5D gained new crossing letters from 3A!
            assert set(eligible) == {"1D", "4D", "5D"}
            assert by_id["1D"] == "__A____"
            assert by_id["4D"] == "B_____"
            assert by_id["5D"] == "M____"
            # Miss 1D, 4D, 5D wrong -> sports_fan limit 3 -> immediate give up!
            return PlayerTurnResponse(
                guesses=[
                    PlayerGuessItem(word_id="1D", guess="XXXXXXX", confidence=0.8),
                    PlayerGuessItem(word_id="4D", guess="YYYYYY", confidence=0.7),
                    PlayerGuessItem(word_id="5D", guess="ZZZZZ", confidence=0.6),
                ]
            )
        raise AssertionError("Should have given up after turn 2")

    llm = ScriptedPlayerLLM(script)
    play_entry, detailed = asyncio.run(
        play_as_persona(llm, store, puzzle, PERSONA_BY_NAME["sports_fan"])
    )
    assert play_entry["words_solved"] == 1
    assert play_entry["gave_up"] is True
    assert detailed["turns_used"] == 2
    assert detailed["word_outcomes"]["3A"] == "solved"
    assert detailed["word_outcomes"]["1D"] == "wrong"
    assert detailed["word_outcomes"]["8A"] == "unreached"


def test_player_flushes_deferred_empties_when_no_more_crossings_exist() -> None:
    store = _sample_news_store()
    puzzle = _sample_puzzle()

    def script(turn: int, prompt: str) -> PlayerTurnResponse:
        start = prompt.index("<clues>\n") + len("<clues>\n")
        end = prompt.index("\n</clues>")
        clues = json.loads(prompt[start:end])
        if turn == 1:
            # Solve 2D (WICKET) — crosses 7A (ACTOR) at 'T' (row 6, col 7).
            # Leaving all other 7 words blank must defer them to turn 2.
            return PlayerTurnResponse(
                guesses=[
                    PlayerGuessItem(word_id="2D", guess="WICKET", confidence=0.9),
                    *[
                        PlayerGuessItem(word_id=c["id"], guess="", confidence=0.0)
                        for c in clues
                        if c["id"] != "2D"
                    ],
                ]
            )
        if turn == 2:
            # Only 7A gained a new letter ('T' at pos 3). Leaving it blank stops crossings,
            # so 7A plus the 6 deferred empties from turn 1 must flush as misses until give-up (3).
            assert [c["id"] for c in clues] == ["7A"]
            assert clues[0]["pattern"] == "__T__"
            return PlayerTurnResponse(
                guesses=[PlayerGuessItem(word_id="7A", guess="", confidence=0.0)]
            )
        raise AssertionError("Should have flushed deferred empties and given up after turn 2")

    llm = ScriptedPlayerLLM(script)
    play_entry, detailed = asyncio.run(
        play_as_persona(llm, store, puzzle, PERSONA_BY_NAME["sports_fan"])
    )
    assert play_entry["words_solved"] == 1
    assert play_entry["gave_up"] is True
    assert detailed["turns_used"] == 3  # turn 1 + turn 2 + deferred-empty flush
    assert detailed["word_outcomes"]["2D"] == "solved"
    assert detailed["word_outcomes"]["7A"] == "passed"
    # Ensure secret tokens from unread topics never entered any LLM prompt!
    for call in llm.calls:
        assert "SECRET_ENT_BODY_TOKEN_XYZ" not in call["prompt"]
        assert "SECRET_CA_BODY_TOKEN_ABC" not in call["prompt"]


def test_no_reading_mode_supplies_no_articles() -> None:
    store = _sample_news_store()
    puzzle = _sample_puzzle()

    def script(turn: int, prompt: str) -> PlayerTurnResponse:
        assert "Arsenal striker" not in prompt
        assert "Space drama trailer" not in prompt
        assert "NONE — leak-measurement run" in prompt
        return PlayerTurnResponse(guesses=[])

    llm = ScriptedPlayerLLM(script)
    play_entry, _ = asyncio.run(
        play_as_persona(llm, store, puzzle, PERSONA_BY_NAME["current_affairs_fan"], no_reading=True)
    )
    assert play_entry["words_solved"] == 0
    assert play_entry["gave_up"] is True


def test_no_attempts_after_give_up_matches_check_puzzle() -> None:
    """Verify attempts stop immediately at the miss limit with zero trailing unreached words."""
    from check_puzzle import check as official_check
    from validator import validate_plays

    store = _sample_news_store()
    puzzle = _sample_puzzle()

    def script(turn: int, prompt: str) -> PlayerTurnResponse:
        start = prompt.index("<clues>\n") + len("<clues>\n")
        end = prompt.index("\n</clues>")
        clues = json.loads(prompt[start:end])
        if turn == 1:
            # Solve 1A-equivalent (1D=TRAILER) + 2D (WICKET), leave remaining 6 blank (triggers turn 2).
            return PlayerTurnResponse(
                guesses=[
                    PlayerGuessItem(word_id="1D", guess="TRAILER", confidence=0.95),
                    PlayerGuessItem(word_id="2D", guess="WICKET", confidence=0.90),
                    *[
                        PlayerGuessItem(word_id=c["id"], guess="", confidence=0.0)
                        for c in clues
                        if c["id"] not in ("1D", "2D")
                    ],
                ]
            )
        # Turn 2: leave all newly unlocked clues blank -> sports_fan (limit=3) must stop at 3 misses.
        return PlayerTurnResponse(
            guesses=[PlayerGuessItem(word_id=c["id"], guess="", confidence=0.0) for c in clues]
        )

    llm = ScriptedPlayerLLM(script)
    sp_entry, sp_det = asyncio.run(
        play_as_persona(llm, store, puzzle, PERSONA_BY_NAME["sports_fan"])
    )
    assert sp_entry["gave_up"] is True
    assert sp_entry["words_solved"] == 2
    # 2 correct + 3 misses = 5 attempts total (no trailing unreached words appended!)
    assert len(sp_entry["attempts"]) == 5
    assert sp_det["word_outcomes"]["4D"] == "unreached" or any(
        v == "unreached" for v in sp_det["word_outcomes"].values()
    )

    # Check exact sequential streak rule matches check_puzzle.py AND validator.py.
    puzzle["plays"] = [
        sp_entry,
        {"persona": "entertainment_fan", "attempts": [{"word": "1D", "guess": ""}] * 4, "gave_up": True, "words_solved": 0},
        {"persona": "current_affairs_fan", "attempts": [{"word": "1D", "guess": ""}] * 6, "gave_up": True, "words_solved": 0},
    ]
    assert validate_plays(puzzle) == []
    assert official_check(puzzle) == []
