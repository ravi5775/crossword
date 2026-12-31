"""Pure-Python beam search crossword grid builder (9x9, 8 connected words, zero LLM calls)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from config import (
    GRID_SIZE,
    MAX_WORD_LEN,
    MIN_WORD_LEN,
    TOPICS,
    WORD_COUNT,
)
from validator import extract_grid_slots, validate_puzzle_structure

TOPIC_IDX = {t: i for i, t in enumerate(TOPICS)}
ACROSS_BIT = 1
DOWN_BIT = 2


@dataclass(frozen=True)
class Candidate:
    answer: str
    topic: str
    article_id: str
    supporting_sentence: str
    in_headline: bool
    body_count: int
    source_title: str
    source_url: str
    published_date: str


@dataclass(frozen=True)
class PlacedWord:
    cand_idx: int
    row: int  # 0-indexed
    col: int  # 0-indexed
    is_across: bool


class GridBuildError(RuntimeError):
    """Raised when no legal 9x9 8-word connected grid can be built from the candidates."""


# Optional callback taking a list[Candidate] of length 8 and returning a bonus/penalty score
# (higher is better; typically negative predicted loss across personas).
GridEvalFn = Callable[[list[Candidate]], float]


class _PartialState:
    __slots__ = (
        "placements",
        "used_mask",
        "letters",
        "masks",
        "crossings",
        "topic_counts",
        "headline_count",
        "total_len",
        "across_count",
        "dup_articles",
        "article_counts",
        "score",
    )

    def __init__(
        self,
        placements: tuple[PlacedWord, ...],
        used_mask: int,
        letters: bytearray,
        masks: bytearray,
        crossings: int,
        topic_counts: tuple[int, int, int],
        headline_count: int,
        total_len: int,
        across_count: int,
        dup_articles: int,
        article_counts: dict[str, int],
        score: float = 0.0,
    ) -> None:
        self.placements = placements
        self.used_mask = used_mask
        self.letters = letters
        self.masks = masks
        self.crossings = crossings
        self.topic_counts = topic_counts
        self.headline_count = headline_count
        self.total_len = total_len
        self.across_count = across_count
        self.dup_articles = dup_articles
        self.article_counts = article_counts
        self.score = score

    def canonical_key(self) -> bytes:
        # Hash the exact letter layout: avoids duplicate grids reached in different orders.
        return bytes(self.letters)


def _can_place(
    letters: bytearray,
    masks: bytearray,
    word_ords: tuple[int, ...],
    row0: int,
    col0: int,
    is_across: bool,
) -> int:
    """Return number of intersections if legal, or -1 if placement violates any grid rule.

    Runs in O(L) where L = len(word).
    """
    length = len(word_ords)
    if is_across:
        if row0 < 0 or row0 >= 9 or col0 < 0 or col0 + length > 9:
            return -1
        base = row0 * 9 + col0
        # No head-to-tail adjacency creating an unlisted horizontal run.
        if col0 > 0 and letters[base - 1] != 0:
            return -1
        if col0 + length < 9 and letters[base + length] != 0:
            return -1
        intersections = 0
        has_above = row0 > 0
        has_below = row0 < 8
        idx = base
        for ch in word_ords:
            cur = letters[idx]
            if cur != 0:
                if cur != ch or (masks[idx] & 1) != 0:
                    return -1
                intersections += 1
            else:
                if has_above and letters[idx - 9] != 0:
                    return -1
                if has_below and letters[idx + 9] != 0:
                    return -1
            idx += 1
        return intersections

    if col0 < 0 or col0 >= 9 or row0 < 0 or row0 + length > 9:
        return -1
    base = row0 * 9 + col0
    # No head-to-tail adjacency creating an unlisted vertical run.
    if row0 > 0 and letters[base - 9] != 0:
        return -1
    if row0 + length < 9 and letters[base + length * 9] != 0:
        return -1
    intersections = 0
    has_left = col0 > 0
    has_right = col0 < 8
    idx = base
    for ch in word_ords:
        cur = letters[idx]
        if cur != 0:
            if cur != ch or (masks[idx] & 2) != 0:
                return -1
            intersections += 1
        else:
            if has_left and letters[idx - 1] != 0:
                return -1
            if has_right and letters[idx + 1] != 0:
                return -1
        idx += 9
    return intersections


def _place(
    state: _PartialState,
    cand_idx: int,
    cand: Candidate,
    word_ords: tuple[int, ...],
    row0: int,
    col0: int,
    is_across: bool,
    new_crossings: int,
) -> _PartialState:
    letters = state.letters.copy()
    masks = state.masks.copy()
    idx = row0 * 9 + col0
    if is_across:
        for ch in word_ords:
            letters[idx] = ch
            masks[idx] |= 1
            idx += 1
    else:
        for ch in word_ords:
            letters[idx] = ch
            masks[idx] |= 2
            idx += 9

    t_idx = TOPIC_IDX.get(cand.topic, -1)
    tc0, tc1, tc2 = state.topic_counts
    if t_idx == 0:
        tc0 += 1
    elif t_idx == 1:
        tc1 += 1
    elif t_idx == 2:
        tc2 += 1

    prev_art = state.article_counts.get(cand.article_id, 0)
    art_counts = state.article_counts.copy()
    art_counts[cand.article_id] = prev_art + 1

    return _PartialState(
        placements=state.placements + (PlacedWord(cand_idx, row0, col0, is_across),),
        used_mask=state.used_mask | (1 << cand_idx),
        letters=letters,
        masks=masks,
        crossings=state.crossings + new_crossings,
        topic_counts=(tc0, tc1, tc2),
        headline_count=state.headline_count + (1 if cand.in_headline else 0),
        total_len=state.total_len + len(word_ords),
        across_count=state.across_count + (1 if is_across else 0),
        dup_articles=state.dup_articles + (1 if prev_art >= 1 else 0),
        article_counts=art_counts,
    )


def _score_state(
    state: _PartialState,
    candidates: list[Candidate],
    *,
    topic_targets: tuple[float, float, float],
    min_per_topic: int,
    max_per_topic: int,
    min_headline_answers: int,
    grid_eval_fn: GridEvalFn | None,
    is_complete: bool,
) -> float:
    n_placed = len(state.placements)
    remaining = WORD_COUNT - n_placed

    # Reward intersections strongly (crosswords feel much better when well-connected).
    score = state.crossings * 2.4

    # Topic mix alignment (soft during expansion, tighter at completion).
    tc0, tc1, tc2 = state.topic_counts
    ratio = n_placed / WORD_COUNT
    for tc_i, tgt_i in ((tc0, topic_targets[0]), (tc1, topic_targets[1]), (tc2, topic_targets[2])):
        if tc_i > max_per_topic:
            score -= (tc_i - max_per_topic) * 9.0
        max_possible = tc_i + remaining
        if max_possible < min_per_topic:
            score -= (min_per_topic - max_possible) * 8.0
        if is_complete:
            score -= abs(tc_i - tgt_i) * 2.0
        else:
            overshoot = tc_i - tgt_i * ratio - 1.0
            if overshoot > 0.0:
                score -= overshoot * 1.6

    # Headline accessibility target.
    if state.headline_count + remaining < min_headline_answers:
        deficit = min_headline_answers - (state.headline_count + remaining)
        score -= deficit * (6.0 if is_complete else 4.0)
    elif state.headline_count >= min_headline_answers and is_complete:
        score += 1.5

    # Prefer distinct source articles.
    score -= state.dup_articles * 3.0

    # Slight preference for balanced word lengths (more interesting than eight 3-letter words).
    avg_len = state.total_len / n_placed
    score -= abs(avg_len - 5.8) * 0.4

    # Balance across vs down orientation.
    if is_complete:
        down_cnt = n_placed - state.across_count
        score -= abs(state.across_count - down_cnt) * 0.6

    # Optional persona-prediction score (from learner.py).
    if grid_eval_fn is not None:
        selected = [candidates[p.cand_idx] for p in state.placements]
        weight = 1.0 if is_complete else 0.25
        score += grid_eval_fn(selected) * weight

    return score


def _render_grid_rows(letters: bytearray) -> list[str]:
    rows: list[str] = []
    for r in range(GRID_SIZE):
        chars = [
            chr(letters[r * GRID_SIZE + c]) if letters[r * GRID_SIZE + c] != 0 else "#"
            for c in range(GRID_SIZE)
        ]
        rows.append("".join(chars))
    return rows


def _precompute_letter_index(
    all_word_ords: list[tuple[int, ...]],
) -> dict[int, list[tuple[int, int]]]:
    index: dict[int, list[tuple[int, int]]] = {}
    for ci, w_ords in enumerate(all_word_ords):
        for pos, ch in enumerate(w_ords):
            index.setdefault(ch, []).append((ci, pos))
    return index


def _connectivity_scores(candidates: list[Candidate]) -> list[float]:
    letter_freq: dict[str, int] = {}
    for cand in candidates:
        for ch in set(cand.answer):
            letter_freq[ch] = letter_freq.get(ch, 0) + 1
    scores: list[float] = []
    for cand in candidates:
        uniq = set(cand.answer)
        raw = sum(letter_freq.get(ch, 0) for ch in uniq)
        # Mildly favor longer words + headline accessibility for seed diversity.
        scores.append(raw + len(cand.answer) * 3.0 + (2.0 if cand.in_headline else 0.0))
    return scores


def _build_seed_states(
    candidates: list[Candidate],
    all_word_ords: list[tuple[int, ...]],
    max_seeds: int = 24,
) -> list[_PartialState]:
    conn = _connectivity_scores(candidates)
    order = sorted(range(len(candidates)), key=lambda i: conn[i], reverse=True)

    # Pick diverse seeds spanning topics and prioritizing length >= 5.
    chosen_indices: list[int] = []
    by_topic: dict[str, list[int]] = {t: [] for t in TOPICS}
    for i in order:
        by_topic.setdefault(candidates[i].topic, []).append(i)

    # Round-robin top candidates across topics.
    for depth in range(6):
        for t in TOPICS:
            bucket = by_topic.get(t, [])
            if depth < len(bucket) and len(chosen_indices) < max(8, max_seeds // 2):
                chosen_indices.append(bucket[depth])
    if len(chosen_indices) < 6:
        for i in order:
            if i not in chosen_indices:
                chosen_indices.append(i)
            if len(chosen_indices) >= min(12, len(candidates)):
                break

    seeds: list[_PartialState] = []
    seen_keys: set[bytes] = set()
    anchor_lines = (2, 4, 6)

    for ci in chosen_indices:
        cand = candidates[ci]
        w_ords = all_word_ords[ci]
        length = len(w_ords)
        center_start = (GRID_SIZE - length) // 2
        for is_across in (True, False):
            for line in anchor_lines:
                row0, col0 = (line, center_start) if is_across else (center_start, line)
                empty_letters = bytearray(GRID_SIZE * GRID_SIZE)
                empty_masks = bytearray(GRID_SIZE * GRID_SIZE)
                if _can_place(empty_letters, empty_masks, w_ords, row0, col0, is_across) < 0:
                    continue
                base = _PartialState(
                    placements=(),
                    used_mask=0,
                    letters=empty_letters,
                    masks=empty_masks,
                    crossings=0,
                    topic_counts=(0, 0, 0),
                    headline_count=0,
                    total_len=0,
                    across_count=0,
                    dup_articles=0,
                    article_counts={},
                )
                st = _place(base, ci, cand, w_ords, row0, col0, is_across, 0)
                key = st.canonical_key()
                if key not in seen_keys:
                    seen_keys.add(key)
                    seeds.append(st)
                if len(seeds) >= max_seeds:
                    return seeds
    return seeds


def _run_beam(
    candidates: list[Candidate],
    all_word_ords: list[tuple[int, ...]],
    letter_index: dict[int, list[tuple[int, int]]],
    *,
    beam_width: int,
    topic_targets: tuple[float, float, float],
    min_per_topic: int,
    max_per_topic: int,
    min_headline_answers: int,
    max_words_per_article: int,
    grid_eval_fn: GridEvalFn | None,
) -> _PartialState | None:
    beam = _build_seed_states(
        candidates, all_word_ords, max_seeds=min(24, max(12, beam_width // 10))
    )
    if not beam:
        return None

    cand_lens = [len(w) for w in all_word_ords]
    cand_art_ids = [c.article_id for c in candidates]
    # Compact precomputed letter_index tuples: (ci, pos, w_ords, w_len, art_id)
    fast_index: dict[int, list[tuple[int, int, tuple[int, ...], int, str]]] = {
        ch: [
            (ci, pos, all_word_ords[ci], cand_lens[ci], cand_art_ids[ci])
            for ci, pos in entries
        ]
        for ch, entries in letter_index.items()
    }

    for step in range(2, WORD_COUNT + 1):
        is_complete = step == WORD_COUNT
        next_by_key: dict[bytes, _PartialState] = {}

        for state in beam:
            seen_moves: set[int] = set()
            letters = state.letters
            masks = state.masks
            used_mask = state.used_mask
            art_counts = state.article_counts
            # Iterate only placed words' cells (much faster than scanning all 81 cells).
            for pw in state.placements:
                pw_len = cand_lens[pw.cand_idx]
                cross_across = not pw.is_across
                r, c = pw.row, pw.col
                if pw.is_across:
                    dr, dc = 0, 1
                else:
                    dr, dc = 1, 0
                dir_bit = 1 if cross_across else 0
                for _ in range(pw_len):
                    idx = r * 9 + c
                    if masks[idx] != 3:
                        ch = letters[idx]
                        entries = fast_index.get(ch)
                        if entries:
                            for ci, pos, w_ords, w_len, art_id in entries:
                                if used_mask & (1 << ci):
                                    continue
                                if cross_across:
                                    col0 = c - pos
                                    if col0 < 0 or col0 + w_len > 9:
                                        continue
                                    row0 = r
                                else:
                                    row0 = r - pos
                                    if row0 < 0 or row0 + w_len > 9:
                                        continue
                                    col0 = c
                                if art_counts.get(art_id, 0) >= max_words_per_article:
                                    continue
                                move = (ci << 9) | (row0 << 5) | (col0 << 1) | dir_bit
                                if move in seen_moves:
                                    continue
                                seen_moves.add(move)

                                intersections = _can_place(
                                    letters, masks, w_ords, row0, col0, cross_across
                                )
                                if intersections < 1:
                                    continue

                                child = _place(
                                    state, ci, candidates[ci], w_ords, row0, col0, cross_across, intersections
                                )
                                key = child.canonical_key()
                                if key in next_by_key:
                                    continue
                                child.score = _score_state(
                                    child,
                                    candidates,
                                    topic_targets=topic_targets,
                                    min_per_topic=min_per_topic,
                                    max_per_topic=max_per_topic,
                                    min_headline_answers=min_headline_answers,
                                    grid_eval_fn=grid_eval_fn,
                                    is_complete=is_complete,
                                )
                                next_by_key[key] = child
                    r += dr
                    c += dc

        if not next_by_key:
            return None

        ranked = sorted(next_by_key.values(), key=lambda s: s.score, reverse=True)
        beam = ranked[:beam_width]

    return beam[0] if beam else None


def _state_to_puzzle_skeleton(
    state: _PartialState,
    candidates: list[Candidate],
    *,
    puzzle_id: str,
    news_date: str,
) -> tuple[dict, list[tuple[dict, Candidate]]]:
    grid_rows = _render_grid_rows(state.letters)
    slots = extract_grid_slots(grid_rows)

    placed_by_pos: dict[tuple[int, int, str], Candidate] = {}
    for pw in state.placements:
        direction = "across" if pw.is_across else "down"
        placed_by_pos[(pw.row + 1, pw.col + 1, direction)] = candidates[pw.cand_idx]

    words_out: list[dict] = []
    paired: list[tuple[dict, Candidate]] = []
    for slot in slots:
        key = (slot["row"], slot["col"], slot["direction"])
        cand = placed_by_pos.get(key)
        if cand is None or cand.answer != slot["answer"]:
            raise GridBuildError(f"Slot mismatch during numbering for {key}: {slot}")
        word_entry = {
            "id": slot["id"],
            "direction": slot["direction"],
            "row": slot["row"],
            "col": slot["col"],
            "answer": cand.answer,
            "clue": "",
            "topic": cand.topic,
            "source": {
                "title": cand.source_title,
                "url": cand.source_url,
                "published_date": cand.published_date,
            },
        }
        words_out.append(word_entry)
        paired.append((word_entry, cand))

    skeleton = {
        "puzzle_id": puzzle_id,
        "news_date": news_date,
        "grid": grid_rows,
        "words": words_out,
    }
    errs = validate_puzzle_structure(skeleton, check_clues=False)
    if errs:
        raise GridBuildError("Built grid failed structural validation: " + "; ".join(errs))
    return skeleton, paired


def build_grid(
    candidates: list[Candidate],
    *,
    puzzle_id: str,
    news_date: str,
    beam_width: int = 200,
    topic_targets: dict[str, float] | None = None,
    min_per_topic: int = 2,
    max_per_topic: int = 4,
    min_headline_answers: int = 0,
    max_words_per_article: int = 1,
    grid_eval_fn: GridEvalFn | None = None,
) -> tuple[dict, list[tuple[dict, Candidate]]]:
    """Build a valid 9x9, 8-word connected crossword using deterministic beam search.

    Returns `(skeleton_puzzle_dict, [(word_dict, candidate), ...])`.
    """
    # Filter duplicates and illegal lengths defensively.
    deduped: list[Candidate] = []
    seen_answers: set[str] = set()
    for c in candidates:
        ans = c.answer.upper()
        if (
            len(ans) < MIN_WORD_LEN
            or len(ans) > MAX_WORD_LEN
            or not ans.isalpha()
            or not ans.isascii()
            or ans in seen_answers
        ):
            continue
        seen_answers.add(ans)
        deduped.append(
            Candidate(
                answer=ans,
                topic=c.topic,
                article_id=c.article_id,
                supporting_sentence=c.supporting_sentence,
                in_headline=c.in_headline,
                body_count=c.body_count,
                source_title=c.source_title,
                source_url=c.source_url,
                published_date=c.published_date,
            )
        )

    if len(deduped) < WORD_COUNT:
        raise GridBuildError(
            f"Need at least {WORD_COUNT} unique valid candidates, got {len(deduped)}."
        )

    tt = topic_targets or {"sports": 3.0, "entertainment": 3.0, "current_affairs": 2.0}
    target_tuple = (
        float(tt.get("sports", 2.67)),
        float(tt.get("entertainment", 2.67)),
        float(tt.get("current_affairs", 2.66)),
    )
    all_word_ords = [tuple(ord(ch) for ch in c.answer) for c in deduped]
    letter_index = _precompute_letter_index(all_word_ords)

    # Progressive fallback ladder per blueprint: widen beam, then relax soft/article caps.
    attempts = [
        (max(100, beam_width), min_per_topic, max_per_topic, min_headline_answers, max(1, max_words_per_article)),
        (max(500, beam_width), min(1, min_per_topic), min(6, max_per_topic + 1), min_headline_answers, max(2, max_words_per_article + 1)),
        (max(1000, beam_width), 0, WORD_COUNT, 0, WORD_COUNT),
    ]

    for bw, min_t, max_t, min_hl, max_art in attempts:
        state = _run_beam(
            deduped,
            all_word_ords,
            letter_index,
            beam_width=bw,
            topic_targets=target_tuple,
            min_per_topic=min_t,
            max_per_topic=max_t,
            min_headline_answers=min_hl,
            max_words_per_article=max_art,
            grid_eval_fn=grid_eval_fn,
        )
        if state is not None and len(state.placements) == WORD_COUNT:
            return _state_to_puzzle_skeleton(
                state,
                deduped,
                puzzle_id=puzzle_id,
                news_date=news_date,
            )

    raise GridBuildError(
        f"Failed to build a valid 9x9 {WORD_COUNT}-word grid from {len(deduped)} candidates."
    )


def compute_word_crossings(puzzle: dict) -> dict[str, list[dict]]:
    """Compute honest crossing geometry (no answers) for player view."""
    words = puzzle["words"]
    cell_map: dict[tuple[int, int], list[tuple[str, int]]] = {}
    for w in words:
        r0, c0 = w["row"] - 1, w["col"] - 1
        dr, dc = (0, 1) if w["direction"] == "across" else (1, 0)
        for pos in range(len(w["answer"])):
            cell = (r0 + pos * dr, c0 + pos * dc)
            cell_map.setdefault(cell, []).append((w["id"], pos))

    crossings: dict[str, list[dict]] = {w["id"]: [] for w in words}
    for entries in cell_map.values():
        if len(entries) == 2:
            (id1, p1), (id2, p2) = entries
            crossings[id1].append({"my_index": p1 + 1, "other_id": id2, "other_index": p2 + 1})
            crossings[id2].append({"my_index": p2 + 1, "other_id": id1, "other_index": p1 + 1})
    return crossings
