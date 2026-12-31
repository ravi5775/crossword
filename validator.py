"""Strict structural and format validator matching assignment rules and check_puzzle.py."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import deque
from pathlib import Path
from typing import Final

from config import (
    GRID_SIZE,
    MAX_WORD_LEN,
    MIN_WORD_LEN,
    PERSONA_BY_NAME,
    PERSONA_NAMES,
    REPO_ROOT,
    VALID_SCHEMA_TOPICS,
    WORD_COUNT,
)

DATE_RE: Final[re.Pattern[str]] = re.compile(r"^\d{4}-\d{2}-\d{2}$")
GRID_ROW_RE: Final[re.Pattern[str]] = re.compile(rf"^[A-Z#]{{{GRID_SIZE}}}$")
ANSWER_RE: Final[re.Pattern[str]] = re.compile(rf"^[A-Z]{{{MIN_WORD_LEN},{MAX_WORD_LEN}}}$")
GUESS_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Z]*$")


def extract_grid_slots(grid: list[str]) -> list[dict]:
    """Scan a 9x9 grid row-major and return all maximal runs (len >= 2) with standard numbering."""
    slots: list[dict] = []
    clue_num = 0
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            if grid[r][c] == "#":
                continue
            starts_across = (
                (c == 0 or grid[r][c - 1] == "#")
                and (c + 1 < GRID_SIZE and grid[r][c + 1] != "#")
            )
            starts_down = (
                (r == 0 or grid[r - 1][c] == "#")
                and (r + 1 < GRID_SIZE and grid[r + 1][c] != "#")
            )
            if not (starts_across or starts_down):
                continue
            clue_num += 1
            if starts_across:
                chars: list[str] = []
                cc = c
                while cc < GRID_SIZE and grid[r][cc] != "#":
                    chars.append(grid[r][cc])
                    cc += 1
                slots.append(
                    {
                        "id": f"{clue_num}A",
                        "direction": "across",
                        "row": r + 1,
                        "col": c + 1,
                        "answer": "".join(chars),
                    }
                )
            if starts_down:
                chars = []
                rr = r
                while rr < GRID_SIZE and grid[rr][c] != "#":
                    chars.append(grid[rr][c])
                    rr += 1
                slots.append(
                    {
                        "id": f"{clue_num}D",
                        "direction": "down",
                        "row": r + 1,
                        "col": c + 1,
                        "answer": "".join(chars),
                    }
                )
    return slots


def is_grid_connected(grid: list[str]) -> bool:
    """Return True iff all non-# cells form a single orthogonally connected component."""
    filled = [
        (r, c)
        for r in range(GRID_SIZE)
        for c in range(GRID_SIZE)
        if grid[r][c] != "#"
    ]
    if not filled:
        return False
    filled_set = set(filled)
    start = filled[0]
    visited = {start}
    q = deque([start])
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nxt = (r + dr, c + dc)
            if nxt in filled_set and nxt not in visited:
                visited.add(nxt)
                q.append(nxt)
    return len(visited) == len(filled_set)


def clue_leaks_answer(clue: str, answer: str) -> bool:
    """Strict leak check matching check_puzzle.py (strips non-letters, catches cross-word leaks)."""
    if not clue or not answer:
        return True
    clue_norm = re.sub(r"[^a-z]", "", clue.lower())
    ans_norm = re.sub(r"[^a-z]", "", answer.lower())
    return ans_norm in clue_norm


def validate_puzzle_structure(puzzle: dict, check_clues: bool = True) -> list[str]:
    """Validate puzzle schema, grid geometry, standard numbering, connectivity, and clues."""
    errors: list[str] = []

    if not isinstance(puzzle, dict):
        return ["Puzzle root must be a JSON object."]

    puzzle_id = puzzle.get("puzzle_id")
    if not isinstance(puzzle_id, str) or not puzzle_id.strip():
        errors.append("puzzle_id must be a non-empty string.")

    news_date = puzzle.get("news_date")
    if not isinstance(news_date, str) or not DATE_RE.fullmatch(news_date):
        errors.append(f"news_date must be YYYY-MM-DD, got {news_date!r}.")

    grid = puzzle.get("grid")
    if not isinstance(grid, list) or len(grid) != GRID_SIZE:
        errors.append(f"grid must be a list of {GRID_SIZE} strings.")
        return errors
    for idx, row in enumerate(grid):
        if not isinstance(row, str) or not GRID_ROW_RE.fullmatch(row):
            errors.append(
                f"grid[{idx}] must be {GRID_SIZE} uppercase A-Z or '#' chars, got {row!r}."
            )
    if errors:
        return errors

    if not is_grid_connected(grid):
        errors.append("Filled grid cells are not all orthogonally connected.")

    slots = extract_grid_slots(grid)
    if len(slots) != WORD_COUNT:
        errors.append(
            f"Grid contains {len(slots)} word slots (len >= 2); expected exactly {WORD_COUNT}. "
            f"Slots: {[(s['id'], s['answer']) for s in slots]}"
        )

    words = puzzle.get("words")
    if not isinstance(words, list) or len(words) != WORD_COUNT:
        errors.append(f"words must be a list of exactly {WORD_COUNT} entries.")
        return errors

    slot_by_id = {s["id"]: s for s in slots}
    seen_ids: set[str] = set()
    seen_answers: set[str] = set()

    for i, w in enumerate(words):
        if not isinstance(w, dict):
            errors.append(f"words[{i}] must be an object.")
            continue
        wid = w.get("id")
        direction = w.get("direction")
        row = w.get("row")
        col = w.get("col")
        answer = w.get("answer")

        if not isinstance(wid, str) or wid in seen_ids:
            errors.append(f"words[{i}] has invalid or duplicate id {wid!r}.")
            continue
        seen_ids.add(wid)

        if not isinstance(answer, str) or not ANSWER_RE.fullmatch(answer):
            errors.append(
                f"word {wid}: answer must be {MIN_WORD_LEN}-{MAX_WORD_LEN} uppercase A-Z chars, got {answer!r}."
            )
        elif answer in seen_answers:
            errors.append(f"word {wid}: duplicate answer {answer!r}.")
        else:
            seen_answers.add(answer)

        slot = slot_by_id.get(wid)
        if slot is None:
            errors.append(
                f"word {wid}: id does not match standard crossword numbering for this grid."
            )
        else:
            if direction != slot["direction"]:
                errors.append(
                    f"word {wid}: direction {direction!r} != expected {slot['direction']!r}."
                )
            if row != slot["row"] or col != slot["col"]:
                errors.append(
                    f"word {wid}: start ({row},{col}) != expected ({slot['row']},{slot['col']})."
                )
            if answer != slot["answer"]:
                errors.append(
                    f"word {wid}: answer {answer!r} != grid letters {slot['answer']!r}."
                )

        if check_clues:
            clue = w.get("clue")
            if not isinstance(clue, str) or not clue.strip():
                errors.append(f"word {wid}: clue must be a non-empty string.")
            elif isinstance(answer, str) and clue_leaks_answer(clue, answer):
                errors.append(f"word {wid}: clue leaks answer {answer!r}.")

            topic = w.get("topic")
            if topic not in VALID_SCHEMA_TOPICS:
                errors.append(
                    f"word {wid}: topic {topic!r} not in {VALID_SCHEMA_TOPICS}."
                )

            source = w.get("source")
            if not isinstance(source, dict):
                errors.append(f"word {wid}: source must be an object.")
            else:
                if not isinstance(source.get("title"), str) or not source["title"].strip():
                    errors.append(f"word {wid}: source.title must be non-empty.")
                if not isinstance(source.get("url"), str) or not source["url"].strip():
                    errors.append(f"word {wid}: source.url must be non-empty.")
                pub = source.get("published_date")
                if pub != news_date:
                    errors.append(
                        f"word {wid}: source.published_date {pub!r} != news_date {news_date!r}."
                    )

    if len(slots) == WORD_COUNT and seen_ids != set(slot_by_id.keys()):
        errors.append(
            f"word ids {sorted(seen_ids)} do not match grid ids {sorted(slot_by_id.keys())}."
        )

    return errors


def validate_plays(puzzle: dict) -> list[str]:
    """Validate the plays array strictly matching check_puzzle.py rules."""
    errors: list[str] = []
    words = puzzle.get("words") or []
    answer_by_id = {w["id"]: w["answer"] for w in words if "id" in w and "answer" in w}

    plays = puzzle.get("plays")
    if not isinstance(plays, list):
        return ["plays must be a list."]

    seen_personas: set[str] = set()
    for i, play in enumerate(plays):
        if not isinstance(play, dict):
            errors.append(f"plays[{i}] must be an object.")
            continue
        persona = play.get("persona")
        if persona not in PERSONA_NAMES:
            errors.append(f"plays[{i}]: invalid persona {persona!r}.")
            continue
        if persona in seen_personas:
            errors.append(f"plays[{i}]: duplicate persona {persona!r}.")
        seen_personas.add(persona)

        limit = PERSONA_BY_NAME[persona].miss_limit
        attempts = play.get("attempts")
        if not isinstance(attempts, list) or not attempts:
            errors.append(f"play {persona}: attempts must be a non-empty list.")
            continue

        streak = 0
        solved: set[str] = set()
        for j, att in enumerate(attempts):
            if not isinstance(att, dict):
                errors.append(f"play {persona} attempts[{j}]: must be an object.")
                continue
            wid = att.get("word")
            guess = att.get("guess")
            if wid not in answer_by_id:
                errors.append(f"play {persona} attempts[{j}]: unknown word {wid!r}.")
                continue
            if not isinstance(guess, str) or not GUESS_RE.fullmatch(guess):
                errors.append(
                    f"play {persona} attempts[{j}]: guess must be '' or uppercase A-Z, got {guess!r}."
                )
                continue
            if streak >= limit:
                errors.append(f"play {persona}: kept playing after giving up.")
                break
            if guess == answer_by_id[wid]:
                solved.add(wid)
                streak = 0
            else:
                streak += 1

        expected_gave_up = streak >= limit
        if not isinstance(play.get("gave_up"), bool) or play.get("gave_up") != expected_gave_up:
            errors.append(
                f"play {persona}: gave_up={play.get('gave_up')!r} does not match attempts ({expected_gave_up})."
            )

        ws = play.get("words_solved")
        if not isinstance(ws, int) or isinstance(ws, bool) or ws != len(solved):
            errors.append(
                f"play {persona}: words_solved={ws!r} != actual solved words {len(solved)}."
            )

    missing = set(PERSONA_NAMES) - seen_personas
    if missing:
        errors.append(f"plays missing personas: {sorted(missing)}.")

    return errors


def validate_puzzle(puzzle: dict, require_plays: bool = True) -> list[str]:
    errs = validate_puzzle_structure(puzzle, check_clues=True)
    if require_plays or "plays" in puzzle:
        errs.extend(validate_plays(puzzle))
    return errs


def validate_puzzle_file(path: Path, require_plays: bool = True) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return validate_puzzle(data, require_plays=require_plays)


def run_official_checker(puzzle_path: Path) -> tuple[bool, str] | None:
    """Run the supplied check_puzzle.py if present in the repo root."""
    checker = REPO_ROOT / "check_puzzle.py"
    if not checker.exists():
        return None
    proc = subprocess.run(
        [sys.executable, str(checker), str(puzzle_path)],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        timeout=30,
    )
    output = (proc.stdout + "\n" + proc.stderr).strip()
    return (proc.returncode == 0, output)
