"""CLI runner for the self-improving news crossword engine.

Modes:
  python run.py                 # Run all 5 automatic learning rounds (resumable)
  python run.py --final         # Generate final-1..3.json on 3 unseen days
  python run.py --compare       # Freeze initial vs final creator on 3 unseen days x 3 repeats
  python run.py --leak-test     # Run player with NO reading material on final-1..3.json
  python run.py --single-date YYYY-MM-DD  # Build & play one puzzle smoke test
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from config import (
    DEFAULT_FINAL_DATES,
    DEFAULT_TRAIN_DATES,
    OUTPUTS_DIR,
    PERSONA_NAMES,
    PLAYBOOK_PATH,
    PLAYS_DIR,
    ROUNDS_DIR,
    ensure_dirs,
    sanitize_secrets,
)
from creator import create_puzzle
from learner import (
    apply_changes_safely,
    choose_ab_winner,
    clone_playbook,
    in_target_band,
    load_playbook,
    mid_distance,
    persona_loss,
    predict_all_personas,
    propose_playbook_changes,
    save_playbook,
    total_loss,
    update_solve_estimates,
)
from llm import GeminiLLMClient, StructuredLLM
from news import fetch_day_news, validate_date_str
from player import play_puzzle_all_personas
from validator import run_official_checker, validate_puzzle, validate_puzzle_file

INITIAL_PLAYBOOK_OUT = OUTPUTS_DIR / "initial_playbook.json"
FINAL_PLAYBOOK_OUT = OUTPUTS_DIR / "final_playbook.json"
IMPROVEMENT_LOG_JSON = OUTPUTS_DIR / "improvement_log.json"
IMPROVEMENT_LOG_MD = OUTPUTS_DIR / "improvement_log.md"
LOOP_STATE_PATH = OUTPUTS_DIR / "loop_state.json"
COMPARISON_JSON = OUTPUTS_DIR / "comparison_report.json"
COMPARISON_MD = OUTPUTS_DIR / "comparison_report.md"
LEAK_TEST_JSON = OUTPUTS_DIR / "leak_test.json"


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _check_and_report(puzzle_path: Path) -> None:
    errs = validate_puzzle_file(puzzle_path, require_plays=True)
    if errs:
        raise RuntimeError(f"Validation failed for {puzzle_path.name}: " + "; ".join(errs))
    official = run_official_checker(puzzle_path)
    if official is not None:
        ok, output = official
        status = "PASS" if ok else "FAIL"
        print(f"  check_puzzle.py {puzzle_path.name}: {status} ({output or 'ok'})")
        if not ok:
            raise RuntimeError(f"Official check_puzzle.py failed for {puzzle_path.name}: {output}")
    else:
        print(f"  internal validator {puzzle_path.name}: PASS (check_puzzle.py not present)")


def _render_improvement_markdown(entries: list[dict]) -> str:
    lines = [
        "# Crossword Creator Improvement Log",
        "",
        "| Round | Date | Status | Playbook | Sports | Ent. | Current | Loss | Pred (S/E/C) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for e in entries:
        solves = e["solves"]
        preds = e["predicted_solves"]
        lines.append(
            f"| {e['round']} | {e['news_date']} | {e['ab_decision']} "
            f"| v{e['active_playbook_version']} "
            f"| {solves['sports_fan']} | {solves['entertainment_fan']} | {solves['current_affairs_fan']} "
            f"| {e['loss']} "
            f"| {preds['sports_fan']:.2f}/{preds['entertainment_fan']:.2f}/{preds['current_affairs_fan']:.2f} |"
        )
    lines.append("")
    for e in entries:
        lines.append(f"## Round {e['round']} ({e['news_date']})")
        if e.get("ab_scores"):
            ab = e["ab_scores"]
            prop_round = ab.get("proposed_in_round")
            prop_label = f"proposed in Round {prop_round}" if prop_round else "proposed in prior round"
            lines.append(
                f"- **A/B Decision ({prop_label}, tested in Round {e['round']}):** "
                f"`{e['ab_decision']}` — old={ab['old_loss']} (v{ab['old_version']}) "
                f"vs candidate={ab['candidate_loss']} (v{ab['candidate_version']})"
            )
            if ab.get("changes_tested"):
                lines.append(f"- **Changes tested ({prop_label}):**")
                for ch in ab["changes_tested"]:
                    val = ch.get("applied_value", ch.get("numeric_value", ch.get("rule_text", "")))
                    lines.append(f"  - `{ch['field']}` ({ch['action']} -> `{val}`)")
        else:
            lines.append(f"- **A/B Decision:** `{e['ab_decision']}`")
        lines.append(f"- **Diagnosis:** {e['diagnosis']}")
        if e.get("proposed_changes"):
            is_untested_final = "untested_post_round_candidate_version" in e
            if is_untested_final:
                lines.append(
                    "- **Proposed changes (post-final-round notes — not tested, not applied to final_playbook.json):**"
                )
            else:
                lines.append(
                    f"- **Proposed changes for next round (Round {e['round'] + 1} A/B test):**"
                )
            for ch in e["proposed_changes"]:
                if ch.get("applied"):
                    flag = "not tested, not applied" if is_untested_final else "applied"
                elif ch.get("blocked_reason"):
                    flag = f"blocked: {ch['blocked_reason']}"
                else:
                    flag = "rejected"
                val = ch.get("applied_value", ch.get("numeric_value", ch.get("rule_text", "")))
                lines.append(
                    f"  - `[{flag}]` `{ch['field']}` ({ch['action']} -> `{val}`): "
                    f"{ch['reason']} | Expected: {ch['expected_effect']}"
                )
        else:
            lines.append("- **Proposed changes:** none")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def _render_comparison_markdown(report: dict) -> str:
    lines = [
        "# Initial vs Final Creator Comparison",
        "",
        f"- Unseen dates: {', '.join(report['dates'])}",
        f"- Player repeats per puzzle: {report['repeats']}",
        f"- Persona results per creator: {report['total_persona_slots']} (9 = 3 days × 3 personas)",
        "",
        "| Creator | Avg Loss | Min/Max Loss | Avg Persona Results in [5, 6] (of 9) |",
        "| --- | --- | --- | --- |",
    ]
    for label in ("initial", "final"):
        s = report["summary"][label]
        lines.append(
            f"| {label} (v{s['playbook_version']}) | {s['avg_loss']:.2f} "
            f"| {s['min_loss']:.2f} / {s['max_loss']:.2f} "
            f"| {s['avg_in_band']:.2f} / 9 |"
        )
    lines.append("")
    delta_loss = report["summary"]["initial"]["avg_loss"] - report["summary"]["final"]["avg_loss"]
    delta_band = report["summary"]["final"]["avg_in_band"] - report["summary"]["initial"]["avg_in_band"]
    lines.append(f"**Loss reduction (initial − final):** {delta_loss:+.2f}")
    lines.append(f"**Target-band gain (final − initial):** {delta_band:+.2f} persona slots")
    lines.append("")
    lines.append(
        "> Note: Three unseen days and five training rounds are a small sample; interpret deltas "
        "alongside per-day variance below."
    )
    lines.append("")
    lines.append("| Date | Creator | Repeat | Sports | Ent. | Current | Loss | In [5,6] |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in report["runs"]:
        sc = row["solves"]
        lines.append(
            f"| {row['news_date']} | {row['creator']} | {row['repeat']} "
            f"| {sc['sports_fan']} | {sc['entertainment_fan']} | {sc['current_affairs_fan']} "
            f"| {row['loss']} | {row['in_band_count']}/3 |"
        )
    return "\n".join(lines).strip() + "\n"


async def _build_and_play(
    llm: StructuredLLM,
    news_store: Any,
    playbook: dict,
    puzzle_id: str,
) -> tuple[dict, dict[str, dict], list[dict], dict[str, dict[str, float]]]:
    puzzle, word_meta = await create_puzzle(llm, news_store, playbook, puzzle_id)
    feats = [(word_meta[w["id"]]["topic"], bool(word_meta[w["id"]]["in_headline"])) for w in puzzle["words"]]
    preds = predict_all_personas(feats, playbook)
    play_entries, detailed_plays = await play_puzzle_all_personas(llm, news_store, puzzle)
    puzzle["plays"] = play_entries
    errs = validate_puzzle(puzzle, require_plays=True)
    if errs:
        raise RuntimeError(f"Generated puzzle {puzzle_id} failed validation: " + "; ".join(errs))
    return puzzle, word_meta, detailed_plays, preds


async def run_learning_loop(
    llm: StructuredLLM,
    dates: list[str],
    *,
    articles_per_topic: int = 10,
    reset: bool = False,
) -> dict:
    """Execute the full 5-round autonomous learning loop (resumable after every round)."""
    ensure_dirs()
    for d in dates:
        validate_date_str(d)

    if reset and LOOP_STATE_PATH.exists():
        LOOP_STATE_PATH.unlink()

    if LOOP_STATE_PATH.exists():
        state = json.loads(LOOP_STATE_PATH.read_text(encoding="utf-8"))
        print(f"Resuming learning loop from round {len(state['entries']) + 1}/{len(dates)}")
    else:
        initial_pb = load_playbook(PLAYBOOK_PATH)
        _write_json(INITIAL_PLAYBOOK_OUT, initial_pb)
        state = {
            "dates": dates,
            "accepted_playbook": clone_playbook(initial_pb),
            "pending_candidate": None,
            "pending_changes": [],
            "pending_proposed_in_round": None,
            "tested_changes_history": [],
            "rejected_signatures": [],
            "entries": [],
        }
        _write_json(LOOP_STATE_PATH, state)

    entries: list[dict] = state["entries"]
    start_idx = len(entries)

    for idx in range(start_idx, len(dates)):
        round_num = idx + 1
        news_date = dates[idx]
        print(f"\n=== Round {round_num}/{len(dates)} | news_date={news_date} ===")
        news_store = fetch_day_news(news_date, articles_per_topic=articles_per_topic)
        print(
            f"  Loaded {len(news_store.articles)} articles "
            f"(S={len(news_store.by_topic.get('sports', []))}, "
            f"E={len(news_store.by_topic.get('entertainment', []))}, "
            f"C={len(news_store.by_topic.get('current_affairs', []))})"
        )

        old_pb = clone_playbook(state["accepted_playbook"])
        ab_scores: dict | None = None

        if state.get("pending_candidate") is None:
            # Round 1 baseline: evaluate initial playbook once.
            puzzle, word_meta, detailed_plays, preds = await _build_and_play(
                llm, news_store, old_pb, f"round-{round_num}"
            )
            decision = "baseline" if round_num == 1 else "no_new_proposal"
            winner_pb = old_pb
            _write_json(ROUNDS_DIR / f"round-{round_num}.json", puzzle)
            _write_json(
                PLAYS_DIR / f"round-{round_num}.json",
                {"puzzle_id": puzzle["puzzle_id"], "word_meta": word_meta, "detailed_plays": detailed_plays, "predictions": preds},
            )
        else:
            # Rounds 2..5: fair same-day A/B test between old playbook and candidate playbook.
            cand_pb = clone_playbook(state["pending_candidate"])
            proposed_in_round = state.get("pending_proposed_in_round")
            changes_tested = [c for c in (state.get("pending_changes") or []) if c.get("applied")]
            print(
                f"  A/B test (proposed in Round {proposed_in_round}): "
                f"old v{old_pb['version']} vs candidate v{cand_pb['version']} on {news_date}"
            )

            old_puzzle, old_meta, old_detailed, old_preds = await _build_and_play(
                llm, news_store, old_pb, f"round-{round_num}-old"
            )
            cand_puzzle, cand_meta, cand_detailed, cand_preds = await _build_and_play(
                llm, news_store, cand_pb, f"round-{round_num}-new"
            )

            decision, winner_pb, winner_puzzle, winner_detailed = choose_ab_winner(
                old_pb, old_puzzle, old_detailed, cand_pb, cand_puzzle, cand_detailed
            )
            ab_scores = {
                "proposed_in_round": proposed_in_round,
                "tested_in_round": round_num,
                "old_version": old_pb["version"],
                "old_loss": total_loss(old_detailed),
                "old_mid_dist": round(mid_distance(old_detailed), 2),
                "old_solves": {p["persona"]: p["words_solved"] for p in old_detailed},
                "candidate_version": cand_pb["version"],
                "candidate_loss": total_loss(cand_detailed),
                "candidate_mid_dist": round(mid_distance(cand_detailed), 2),
                "candidate_solves": {p["persona"]: p["words_solved"] for p in cand_detailed},
                "changes_tested": changes_tested,
            }

            # Record every tested change and block rejected signatures from being re-proposed.
            tested_hist = list(state.get("tested_changes_history") or [])
            rejected_sigs = set(state.get("rejected_signatures") or [])
            for ch in changes_tested:
                val = ch.get("applied_value", ch.get("numeric_value", ch.get("rule_text", "")))
                tested_hist.append(
                    {
                        "proposed_in_round": proposed_in_round,
                        "tested_in_round": round_num,
                        "field": ch["field"],
                        "action": ch["action"],
                        "value": val,
                        "old_loss": ab_scores["old_loss"],
                        "candidate_loss": ab_scores["candidate_loss"],
                        "decision": decision,
                    }
                )
                if decision == "rolled_back" and ch.get("signature"):
                    rejected_sigs.add(ch["signature"])
            state["tested_changes_history"] = tested_hist
            state["rejected_signatures"] = sorted(rejected_sigs)
            if decision == "accepted":
                puzzle, word_meta, detailed_plays, preds = cand_puzzle, cand_meta, cand_detailed, cand_preds
            else:
                puzzle, word_meta, detailed_plays, preds = old_puzzle, old_meta, old_detailed, old_preds

            puzzle["puzzle_id"] = f"round-{round_num}"
            _write_json(ROUNDS_DIR / f"round-{round_num}-old.json", old_puzzle)
            _write_json(ROUNDS_DIR / f"round-{round_num}-new.json", cand_puzzle)
            _write_json(ROUNDS_DIR / f"round-{round_num}.json", puzzle)
            _write_json(
                PLAYS_DIR / f"round-{round_num}.json",
                {
                    "puzzle_id": puzzle["puzzle_id"],
                    "ab_decision": decision,
                    "ab_scores": ab_scores,
                    "word_meta": word_meta,
                    "detailed_plays": detailed_plays,
                    "predictions": preds,
                },
            )
            print(
                f"  A/B verdict: {decision.upper()} "
                f"(old loss={ab_scores['old_loss']}, candidate loss={ab_scores['candidate_loss']})"
            )

        _check_and_report(ROUNDS_DIR / f"round-{round_num}.json")

        # Update 4-bucket solve estimates strictly from the kept puzzle's play log.
        updated_pb = update_solve_estimates(winner_pb, detailed_plays, word_meta)

        solves_map = {p["persona"]: p["words_solved"] for p in detailed_plays}
        loss_val = total_loss(detailed_plays)
        pred_map = {pn: preds[pn]["expected_solves"] for pn in PERSONA_NAMES}
        print(
            f"  Kept solves: S={solves_map['sports_fan']} E={solves_map['entertainment_fan']} "
            f"C={solves_map['current_affairs_fan']} | loss={loss_val}"
        )

        # Reflect with the stronger model to propose <= 2 changes for the next round.
        history_summary = [
            {
                "round": e["round"],
                "news_date": e["news_date"],
                "ab_decision": e["ab_decision"],
                "solves": e["solves"],
                "loss": e["loss"],
            }
            for e in entries
        ]
        reflection = await propose_playbook_changes(
            llm,
            playbook=updated_pb,
            puzzle=puzzle,
            detailed_plays=detailed_plays,
            word_meta_by_id=word_meta,
            predictions=preds,
            history_summary=history_summary,
            tested_changes_history=state.get("tested_changes_history") or [],
        )

        blocked_sigs = set(state.get("rejected_signatures") or [])
        next_candidate, applied_changes = apply_changes_safely(
            updated_pb,
            reflection,
            blocked_signatures=blocked_sigs,
        )
        is_last_round = round_num == len(dates)

        entry = {
            "round": round_num,
            "news_date": news_date,
            "ab_decision": decision,
            "ab_scores": ab_scores,
            "active_playbook_version": updated_pb["version"],
            "solves": solves_map,
            "predicted_solves": pred_map,
            "loss": loss_val,
            "persona_losses": {pn: persona_loss(solves_map[pn]) for pn in PERSONA_NAMES},
            "diagnosis": reflection.diagnosis,
            "proposed_changes": applied_changes,
            "promoted_to_final": decision == "accepted",
        }
        entries.append(entry)

        state["accepted_playbook"] = updated_pb
        if is_last_round:
            # Keep only verified (accepted) changes in the final playbook; log round-5 proposal as notes.
            state["pending_candidate"] = None
            state["pending_changes"] = []
            state["pending_proposed_in_round"] = None
            entry["untested_post_round_candidate_version"] = next_candidate["version"]
        else:
            has_applied = any(c.get("applied") for c in applied_changes)
            state["pending_candidate"] = next_candidate if has_applied else None
            state["pending_changes"] = applied_changes
            state["pending_proposed_in_round"] = round_num if has_applied else None

        _write_json(LOOP_STATE_PATH, state)
        _write_json(IMPROVEMENT_LOG_JSON, entries)
        IMPROVEMENT_LOG_MD.write_text(_render_improvement_markdown(entries), encoding="utf-8")

    # Persist frozen final playbook (and update working playbook.json).
    final_pb = clone_playbook(state["accepted_playbook"])
    _write_json(FINAL_PLAYBOOK_OUT, final_pb)
    save_playbook(final_pb, PLAYBOOK_PATH)
    print(f"\nLearning loop complete. Final verified playbook: v{final_pb['version']} -> {FINAL_PLAYBOOK_OUT}")
    print(f"Improvement log written to {IMPROVEMENT_LOG_JSON} and {IMPROVEMENT_LOG_MD}")
    return {"final_playbook": final_pb, "entries": entries}


async def run_final_puzzles(
    llm: StructuredLLM,
    dates: list[str],
    *,
    articles_per_topic: int = 10,
) -> list[Path]:
    """Generate final-1.json, final-2.json, final-3.json using the frozen final playbook."""
    if len(dates) != 3:
        raise ValueError(f"--final requires exactly 3 unseen dates, got {len(dates)}: {dates}")
    ensure_dirs()
    pb_path = FINAL_PLAYBOOK_OUT if FINAL_PLAYBOOK_OUT.exists() else PLAYBOOK_PATH
    final_pb = load_playbook(pb_path)
    out_paths: list[Path] = []

    for i, news_date in enumerate(dates, start=1):
        validate_date_str(news_date)
        pid = f"final-{i}"
        print(f"\n=== Generating {pid} ({news_date}) with playbook v{final_pb['version']} ===")
        news_store = fetch_day_news(news_date, articles_per_topic=articles_per_topic)
        puzzle, word_meta, detailed_plays, preds = await _build_and_play(
            llm, news_store, final_pb, pid
        )
        out_path = OUTPUTS_DIR / f"{pid}.json"
        _write_json(out_path, puzzle)
        _write_json(
            PLAYS_DIR / f"{pid}.json",
            {"puzzle_id": pid, "word_meta": word_meta, "detailed_plays": detailed_plays, "predictions": preds},
        )
        _check_and_report(out_path)
        solves_map = {p["persona"]: p["words_solved"] for p in detailed_plays}
        print(
            f"  Solves: S={solves_map['sports_fan']} E={solves_map['entertainment_fan']} "
            f"C={solves_map['current_affairs_fan']} | loss={total_loss(detailed_plays)}"
        )
        out_paths.append(out_path)
    return out_paths


async def run_comparison(
    llm: StructuredLLM,
    dates: list[str],
    *,
    repeats: int = 3,
    articles_per_topic: int = 10,
) -> dict:
    """Freeze initial vs final creator and compare both on the same unseen days x repeats."""
    ensure_dirs()
    if not INITIAL_PLAYBOOK_OUT.exists() or not FINAL_PLAYBOOK_OUT.exists():
        raise RuntimeError(
            "Both outputs/initial_playbook.json and outputs/final_playbook.json are required. "
            "Run `python run.py` first."
        )
    initial_pb = load_playbook(INITIAL_PLAYBOOK_OUT)
    final_pb = load_playbook(FINAL_PLAYBOOK_OUT)

    runs: list[dict] = []
    by_label: dict[str, list[dict]] = {"initial": [], "final": []}

    for news_date in dates:
        validate_date_str(news_date)
        news_store = fetch_day_news(news_date, articles_per_topic=articles_per_topic)
        for label, pb in (("initial", initial_pb), ("final", final_pb)):
            pid = f"compare-{label}-{news_date}"
            puzzle, word_meta, _, _ = await create_puzzle_for_compare(llm, news_store, pb, pid)
            _write_json(ROUNDS_DIR / f"{pid}.json", puzzle)
            for rep in range(1, repeats + 1):
                # Bypass cache on repeats > 1 so repeat runs measure live player variance.
                prev_bypass = getattr(llm, "bypass_cache", False)
                if rep > 1 and hasattr(llm, "bypass_cache"):
                    llm.bypass_cache = True
                try:
                    _, detailed = await play_puzzle_all_personas(llm, news_store, puzzle)
                finally:
                    if hasattr(llm, "bypass_cache"):
                        llm.bypass_cache = prev_bypass
                solves = {p["persona"]: p["words_solved"] for p in detailed}
                loss_val = total_loss(detailed)
                in_band = sum(1 for v in solves.values() if in_target_band(v))
                row = {
                    "news_date": news_date,
                    "creator": label,
                    "repeat": rep,
                    "solves": solves,
                    "loss": loss_val,
                    "in_band_count": in_band,
                    "word_count": len(word_meta),
                }
                runs.append(row)
                by_label[label].append(row)

    # Compute per-repeat aggregate (over the 3 days = 9 persona slots) then average over repeats.
    summary: dict[str, dict] = {}
    for label, pb in (("initial", initial_pb), ("final", final_pb)):
        rep_losses = []
        rep_in_band = []
        for rep in range(1, repeats + 1):
            slice_rows = [r for r in by_label[label] if r["repeat"] == rep]
            rep_losses.append(sum(r["loss"] for r in slice_rows))
            rep_in_band.append(sum(r["in_band_count"] for r in slice_rows))
        summary[label] = {
            "playbook_version": pb["version"],
            "avg_loss": round(sum(rep_losses) / len(rep_losses), 3),
            "min_loss": float(min(rep_losses)),
            "max_loss": float(max(rep_losses)),
            "avg_in_band": round(sum(rep_in_band) / len(rep_in_band), 3),
        }

    report = {
        "dates": dates,
        "repeats": repeats,
        "total_persona_slots": len(dates) * 3,
        "summary": summary,
        "runs": runs,
    }
    _write_json(COMPARISON_JSON, report)
    COMPARISON_MD.write_text(_render_comparison_markdown(report), encoding="utf-8")
    print(f"\nComparison report written to {COMPARISON_JSON} and {COMPARISON_MD}")
    print(COMPARISON_MD.read_text(encoding="utf-8"))
    return report


async def create_puzzle_for_compare(
    llm: StructuredLLM,
    news_store: Any,
    playbook: dict,
    puzzle_id: str,
) -> tuple[dict, dict[str, dict], None, None]:
    puzzle, word_meta = await create_puzzle(llm, news_store, playbook, puzzle_id)
    return puzzle, word_meta, None, None


async def run_leak_test(llm: StructuredLLM, puzzle_paths: list[Path]) -> dict:
    """Measure training-data memorization leak by running the player with NO reading at all."""
    results: list[dict] = []
    for path in puzzle_paths:
        puzzle = json.loads(path.read_text(encoding="utf-8"))
        news_store = fetch_day_news(puzzle["news_date"])
        _, detailed = await play_puzzle_all_personas(
            llm, news_store, puzzle, no_reading=True
        )
        solves = {p["persona"]: p["words_solved"] for p in detailed}
        results.append(
            {
                "puzzle_id": puzzle["puzzle_id"],
                "news_date": puzzle["news_date"],
                "no_reading_solves": solves,
                "avg_no_reading_solves": round(sum(solves.values()) / len(solves), 2),
                "details": detailed,
            }
        )
        print(
            f"  Leak test {puzzle['puzzle_id']} ({puzzle['news_date']}): "
            f"no-reading solves S={solves['sports_fan']} E={solves['entertainment_fan']} "
            f"C={solves['current_affairs_fan']}"
        )
    report = {"results": results}
    _write_json(LEAK_TEST_JSON, report)
    print(f"Leak test written to {LEAK_TEST_JSON}")
    return report


async def _async_main(args: argparse.Namespace) -> None:
    llm = GeminiLLMClient()
    if args.single_date:
        validate_date_str(args.single_date)
        pb = load_playbook(PLAYBOOK_PATH)
        store = fetch_day_news(args.single_date, articles_per_topic=args.articles_per_topic)
        puzzle, meta, detailed, preds = await _build_and_play(llm, store, pb, f"smoke-{args.single_date}")
        out = OUTPUTS_DIR / f"smoke-{args.single_date}.json"
        _write_json(out, puzzle)
        _write_json(PLAYS_DIR / f"smoke-{args.single_date}.json", {"word_meta": meta, "detailed_plays": detailed, "predictions": preds})
        _check_and_report(out)
        print("Solves:", {p["persona"]: p["words_solved"] for p in detailed})
    elif args.final:
        dates = args.dates or list(DEFAULT_FINAL_DATES)
        await run_final_puzzles(llm, dates, articles_per_topic=args.articles_per_topic)
    elif args.compare:
        dates = args.dates or list(DEFAULT_FINAL_DATES)
        await run_comparison(llm, dates, repeats=args.repeats, articles_per_topic=args.articles_per_topic)
    elif args.leak_test:
        paths = [OUTPUTS_DIR / f"final-{i}.json" for i in (1, 2, 3)]
        missing = [p.name for p in paths if not p.exists()]
        if missing:
            raise RuntimeError(f"Missing final puzzles for --leak-test: {missing}. Run --final first.")
        await run_leak_test(llm, paths)
    else:
        dates = args.dates or list(DEFAULT_TRAIN_DATES)
        await run_learning_loop(
            llm,
            dates,
            articles_per_topic=args.articles_per_topic,
            reset=args.reset,
        )

    print(
        f"\nLLM stats: live_calls={llm.stats.live_calls}, "
        f"cache_hits={llm.stats.cache_hits}, "
        f"input_tokens={llm.stats.input_tokens}, "
        f"output_tokens={llm.stats.output_tokens}"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Self-improving daily news crossword engine.")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--final", action="store_true", help="Generate final-1..3.json on 3 unseen days.")
    mode.add_argument("--compare", action="store_true", help="Compare frozen initial vs final creator.")
    mode.add_argument("--leak-test", action="store_true", help="Measure no-reading memorization leak.")
    mode.add_argument("--single-date", type=str, help="Build & play one puzzle smoke test (YYYY-MM-DD).")
    p.add_argument("--dates", nargs="+", help="Override YYYY-MM-DD date list.")
    p.add_argument("--repeats", type=int, default=3, help="Player repeats per puzzle in --compare.")
    p.add_argument("--articles-per-topic", type=int, default=10, help="Target Guardian articles per topic.")
    p.add_argument("--reset", action="store_true", help="Discard loop_state.json and restart round 1.")
    return p.parse_args()


def main() -> None:
    try:
        asyncio.run(_async_main(parse_args()))
    except Exception as exc:
        print(f"ERROR: {sanitize_secrets(str(exc))}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
