"""Tests for beam-search grid building, numbering, and structural validation."""

from __future__ import annotations

import random
import time

from config import TOPICS
from grid import Candidate, build_grid
from validator import (
    clue_leaks_answer,
    extract_grid_slots,
    validate_plays,
    validate_puzzle_structure,
)

SAMPLE_WORD_BANK = [
    "ARSENAL", "STRIKER", "WICKET", "BOWLER", "CAPTAIN", "PENALTY", "DERBY", "ASHES",
    "STADIUM", "TROPHY", "CRICKET", "UMPIRE", "INNINGS", "CORNER", "REFEREE", "MEDAL",
    "KEEPER", "PITCH", "RUNS", "GOAL", "MATCH", "TEST", "CLUB", "LEAGUE", "FINAL",
    "ALBUM", "SINGER", "ACTOR", "TRAILER", "CINEMA", "STUDIO", "OSCARS", "DRAMA",
    "COMEDY", "CONCERT", "GUITAR", "LYRICS", "SCRIPT", "SEQUEL", "SERIES", "AWARD",
    "STAGE", "THEATER", "VOCALS", "REMIX", "STREAM", "CHART", "VINYL", "SCENE", "CAST",
    "SENATE", "TARIFF", "BUDGET", "MERGER", "SUMMIT", "VOTERS", "BANKER", "MARKET",
    "POLICY", "REFORM", "EXPORT", "CARBON", "CHIPSET", "ROBOTS", "STARTUP", "MODEL",
    "ENERGY", "PROFIT", "GROWTH", "DECREE", "TREATY", "BROKER", "RETAIL", "SIGNAL", "TAXES",
]


def _make_candidates(words: list[str], seed: int) -> list[Candidate]:
    rng = random.Random(seed)
    cands: list[Candidate] = []
    for idx, w in enumerate(words):
        topic = TOPICS[idx % 3]
        cands.append(
            Candidate(
                answer=w,
                topic=topic,
                article_id=f"{topic}/2026/dec/30/art-{idx}",
                supporting_sentence=f"The report featured {w} prominently.",
                in_headline=rng.random() < 0.5,
                body_count=rng.randint(1, 5),
                source_title=f"Sample headline {idx}",
                source_url=f"https://example.com/{topic}/{idx}",
                published_date="2026-12-30",
            )
        )
    return cands


def test_pdf_sample_grid_numbering_matches_spec() -> None:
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
    slots = extract_grid_slots(grid)
    by_id = {s["id"]: (s["direction"], s["row"], s["col"], s["answer"]) for s in slots}
    assert by_id == {
        "1D": ("down", 1, 1, "TRAILER"),
        "2D": ("down", 1, 7, "WICKET"),
        "3A": ("across", 3, 1, "ALBUM"),
        "4D": ("down", 3, 3, "BUDGET"),
        "5D": ("down", 3, 5, "MEDAL"),
        "6D": ("down", 4, 9, "MERGER"),
        "7A": ("across", 6, 5, "ACTOR"),
        "8A": ("across", 9, 4, "SINGER"),
    }


def test_100_random_sets_of_45_words_all_pass() -> None:
    rng = random.Random(42)
    t0 = time.perf_counter()
    for trial in range(100):
        words = rng.sample(SAMPLE_WORD_BANK, 45)
        cands = _make_candidates(words, seed=trial)
        skeleton, paired = build_grid(
            cands,
            puzzle_id=f"bench-{trial}",
            news_date="2026-12-30",
            beam_width=200,
            min_headline_answers=3,
        )
        assert len(paired) == 8
        errs = validate_puzzle_structure(skeleton, check_clues=False)
        assert errs == [], f"Trial {trial} failed: {errs}"
    avg_sec = (time.perf_counter() - t0) / 100.0
    assert avg_sec < 0.7, f"Average grid build too slow: {avg_sec:.3f}s"


def test_validator_rejects_bad_puzzles() -> None:
    # Unlisted 2-letter run ("AB" touching)
    bad_grid = [
        "CAT######",
        "AB#######",
        "R########",
        "#########",
        "#########",
        "#########",
        "#########",
        "#########",
        "#########",
    ]
    slots = extract_grid_slots(bad_grid)
    assert len(slots) != 8
    errs = validate_puzzle_structure(
        {"puzzle_id": "x", "news_date": "2026-12-30", "grid": bad_grid, "words": []},
        check_clues=False,
    )
    assert errs

    # Disconnected grid
    disc_grid = [
        "ALBUM####",
        "#########",
        "####ACTOR",
        "#########",
        "#########",
        "#########",
        "#########",
        "#########",
        "#########",
    ]
    errs2 = validate_puzzle_structure(
        {"puzzle_id": "x", "news_date": "2026-12-30", "grid": disc_grid, "words": []},
        check_clues=False,
    )
    assert any("connected" in e.lower() for e in errs2)

    assert clue_leaks_answer("Space drama trailer broke records", "TRAILER")
    assert not clue_leaks_answer("Two-minute preview that broke a record", "TRAILER")


def test_answer_hidden_across_clue_words_is_caught() -> None:
    # Matches check_puzzle.py line 45: strips spaces/punctuation before substring search.
    assert clue_leaks_answer("The star gate opened early", "ARGA")
    assert clue_leaks_answer("A car tune played on radio", "ART")
    assert clue_leaks_answer("She went to the sea-side", "EASI")
    assert clue_leaks_answer("Top p-layer of the season", "PLAYER")
    assert not clue_leaks_answer("World-class darts champion from Doncaster", "GREAVES")


def test_validate_plays_counts_and_duplicates() -> None:
    puzzle = {
        "words": [{"id": "1A", "answer": "ALPHA"}, {"id": "2D", "answer": "ACTOR"}],
        "plays": [
            {
                "persona": "sports_fan",
                "attempts": [{"word": "1A", "guess": "ALPHA"}, {"word": "2D", "guess": ""}],
                "gave_up": False,
                "words_solved": 2,  # Wrong count!
            },
            {
                "persona": "entertainment_fan",
                "attempts": [{"word": "1A", "guess": "ALPHA"}, {"word": "2D", "guess": "ACTOR"}],
                "gave_up": False,
                "words_solved": 2,
            },
            {
                "persona": "current_affairs_fan",
                "attempts": [{"word": "1A", "guess": ""}, {"word": "2D", "guess": ""}],
                "gave_up": False,
                "words_solved": 0,
            },
        ],
    }
    errs = validate_plays(puzzle)
    assert any("words_solved" in e for e in errs)
