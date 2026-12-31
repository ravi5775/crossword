# Self-Improving News Crossword Engine

Two-agent Python engine that builds and plays daily 9×9, 8-word connected news crosswords, with an automatic self-improvement loop driven solely by play logs.

## Architecture

- **`news.py`**: Fetches one day of news from The Guardian Open Platform (cached under `cache/news/<date>.json`), drops live blogs/opinion/puzzles, keeps ~10 articles per topic (`sports`, `entertainment`, `current_affairs`), and indexes them in plain dictionaries (`articles_by_id`, `word_to_articles`).
- **`grid.py`**: Pure-Python beam search grid builder (no LLM calls). Precomputes letter crossings, enforces legal crossword placement in `O(L)`, deduplicates grids by canonical byte hash, scores crossings/topic mix/headline accessibility/predicted solves, numbers the grid row-major, and validates against structural rules.
- **`llm.py`**: Async Gemini client (`google-genai`) with disk response caching (`cache/llm/`), shared per-model RPM + TPM sliding-window rate limiters, persistent daily call caps, timeouts, retries, structured Pydantic JSON output, zero tools, and prompt-injection delimiters.
- **`creator.py`**: Batched candidate extraction (1 call/topic), strict code verification (3–9 A–Z, exists in article, matching date, deduplicated, feature-tagged), beam-search grid construction, batched clue generation, strict answer-leak check, and fact-check + up to 2 rewrites.
- **`player.py`**: Fixed player running 3 personas concurrently (`sports_fan` limit 3, `entertainment_fan` limit 4, `current_affairs_fan` limit 6). Each sees full articles only on its own topic and headlines only for everything else—never answers, topics, sources, or unread article bodies. Runtime leak assertions verify isolation. Also supports `--leak-test` (no reading at all).
  - **Deferred blanks (kept by design):** If a persona solves ≥ 1 word on a turn and reveals crossing letters on unsolved clues, blank (`""`) answers from that turn are deferred so the solver can revisit them after seeing the new letters (like skipping a hard clue on paper). When no new crossing letters unlock, blanks count as misses immediately (and any remaining deferred blanks are flushed as misses until exhaustion or give-up). This makes the player more forgiving than penalizing skipped clues before crossings fill in.
  - **Zero-confidence guesses (kept by design):** Any non-empty guess counts as a real attempt even if the model reports `confidence=0.0`, avoiding an arbitrary confidence threshold parameter.
- **`learner.py`**: Tracks 4-bucket solve estimates per persona (`own_headline`, `own_body`, `other_headline`, `other_body`, initialized at 1/2), computes exact DP expected solves/loss, runs reflection via `gemini-3.8-flash` to propose ≤ 2 bounded updates to `playbook.json`, enforces strict safety limits, and A/B tests each change against the previous playbook on the next day's unseen news (rolling back regressions).
- **`validator.py`**: Mirrors all structural and play-format checks from the assignment brief, and invokes `check_puzzle.py` automatically when present in the repo root.
- **`playbook.json`**: The only artifact the creator is allowed to mutate.
- **`run.py`**: Single-command autonomous runner (`python run.py`), plus `--final`, `--compare`, `--leak-test`, and `--single-date`.

## Setup

1. Create and activate a virtual environment (Python 3.12+):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Configure API keys:
   ```powershell
   Copy-Item .env.example .env
   ```
   Fill in `GEMINI_API_KEY` and `GUARDIAN_API_KEY` in `.env` (never commit `.env`).
   *(Note: if `gemini-3.8-flash` returns `503`/`504` high-demand timeouts, set `GEMINI_REFLECT_MODEL=gemini-3-flash-preview` in `.env`; non-lite reflection calls automatically cap `thinking_budget=512` for reliable latency.)*
3. Ensure the assignment's supplied `check_puzzle.py` is in this directory (already included here) so every generated puzzle is validated by both `validator.py` and `check_puzzle.py`.

## Run steps

```powershell
# 1. Optional single-day smoke test
python run.py --single-date 2026-12-21

# 2. Run all 5 autonomous learning rounds (resumable; saves after every round)
python run.py
# (Default dates: 2026-12-21 2026-12-22 2026-12-23 2026-12-28 2026-12-29)

# 3. Generate the 3 final submission puzzles (include the day before submitting!)
python run.py --final --dates 2026-12-30 2026-12-31 2027-01-01

# 4. Validate each final puzzle with the supplied checker
python check_puzzle.py outputs/final-1.json
python check_puzzle.py outputs/final-2.json
python check_puzzle.py outputs/final-3.json

# 5. Prove real improvement: frozen initial vs final creator on the same unseen days x 3 repeats
python run.py --compare --dates 2026-12-30 2026-12-31 2027-01-01 --repeats 3

# 6. Measure memorization leak (player with zero reading material; kept out of learning loop)
python run.py --leak-test
```

## Outputs

- `outputs/final-1.json`, `outputs/final-2.json`, `outputs/final-3.json` — submission puzzles
- `outputs/improvement_log.json` & `outputs/improvement_log.md` — per-round autonomous learning log
- `outputs/initial_playbook.json` & `outputs/final_playbook.json` — frozen v1 and final verified creator states
- `outputs/comparison_report.json` & `outputs/comparison_report.md` — unseen-day A/B proof
- `outputs/leak_test.json` — no-reading memorization audit

## Tests (offline, no API keys required)

```powershell
pytest -v
```

Includes:
- Grid builder tests + 100 random 45-word benchmark verifying 100/100 valid 9×9, 8-word connected grids and fast runtime.
- Validator tests covering connectivity, unlisted runs, standard numbering, answer leaks, and play counts.
- Player isolation & turn-rule tests (miss limits 3/4/6, retry only after crossing letter, deferred empty passes, zero unread body leaks, no-reading mode).
- Learner tests (loss function, exact DP prediction, 4-bucket updates, bounded/safe playbook mutation, prompt-injection rejection, A/B rollback).
- Full offline 5-round end-to-end simulation using a deterministic fake LLM backend.

## Security & Hygiene

- `.env` and `cache/` are gitignored; Guardian `api-key` is scrubbed from logs, errors, and filenames.
- Before pushing a public repo, scan Git history for secrets (e.g. `gitleaks detect`).
- Untrusted news text is delimited in XML data blocks, the model receives zero tools, and outputs are validated via strict Pydantic JSON schemas.
- Self-updates modify only bounded values and short rules in `playbook.json`—never source code.
