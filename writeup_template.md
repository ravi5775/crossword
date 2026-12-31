# Crossword Engine Write-Up (One-Page Template)

> Fill in the bracketed sections after running `python run.py`, `python run.py --final`, `python run.py --compare`, and `python run.py --leak-test` with live API keys.

## 1. Key Architecture Choices
- **Hybrid split (code for search/scoring, LLMs for language):** A pure-Python beam search (`grid.py`) builds and validates the 9×9, 8-word connected grid in milliseconds with zero LLM calls, while Gemini handles only candidate extraction, clue writing, fact-checking, play, and reflection.
- **Models & cost control:** `gemini-3.5-flash-lite` runs extraction, clues, fact-checking, and the fixed player (`temperature=0.0`); `gemini-3.8-flash` runs once per round strictly for reflection. All responses are disk-cached by prompt/schema hash behind shared per-model RPM + TPM limiters and daily call caps.
- **News store:** The Guardian Open Platform API supplies ~10 non-live, non-opinion articles per topic per day, cached locally and indexed in plain dictionaries (`articles_by_id`, `word_to_articles`) for `O(1)` lookups. *Note: Guardian coverage leans British and Australian.*
- **Two-channel learning:** (1) Quantitative 4-bucket solve estimates per persona (`own/other × headline/body`, Laplace prior `1/2`) feeding an exact DP predictor during grid search; (2) Qualitative reflection proposing ≤ 2 bounded updates to `playbook.json`, verified via same-day A/B testing with automatic rollback on regression.
- **Honest player isolation:** Each persona reads full articles only on its own topic and headlines only elsewhere; runtime assertions block forbidden keys (`answer`, `source`, `topic`, `url`) and unread body text.

## 2. Rejected Options
- **LLM-drawn grid:** Language models frequently break orthogonality, introduce accidental 2-letter runs, or fail connectivity.
- **Vector database / RAG:** Only ~30 articles exist per day; exact Python dictionaries are faster, deterministic, and eliminate retrieval drift.
- **LLM-as-judge clue scoring for learning:** The assignment specifies learning from *play results only*, not subjective clue grades.

## 3. What the Creator Learned (5 Autonomous Rounds)
- Dates run: `[2026-12-21, 2026-12-22, 2026-12-23, 2026-12-28, 2026-12-29]`
- Round-by-round summary (from `outputs/improvement_log.md`): `[paste concise table + accepted vs rolled_back decisions]`
- Starting hunch tested (headline accessibility): `[state whether raising/lowering min_headline_answers helped sports_fan (3-miss limit) and others]`
- Calibration (predicted vs actual solves): `[note crossing-letter uplift vs the DP independence assumption]`

## 4. Did It Really Improve?
- Frozen `initial_playbook.json` vs `final_playbook.json` on the same 3 unseen days × 3 repeats (`outputs/comparison_report.md`):
  - Initial avg loss: `[X]` | Avg persona slots in [5, 6]: `[Y / 9]`
  - Final avg loss: `[X']` | Avg persona slots in [5, 6]: `[Y' / 9]`
- *Caveat:* 5 training rounds (each on different news) and 3 unseen test days are a small sample; report variance honestly alongside the mean.

## 5. Where the Player Differs from a Real Person
- **Auto-check feedback:** Telling the player immediately when a guess is right (filling crossing letters) mirrors an app with auto-check rather than paper solving.
- **Deferred blank answers (more forgiving):** When a persona solves a word that reveals crossing letters on unsolved clues, blank (`""`) answers from that turn are deferred rather than charged immediately, mimicking a solver skipping a hard clue until letters appear. Blanks still count as misses as soon as no new crossings unlock, and any remaining deferred blanks are flushed at the end. This makes the player more forgiving than quitting mid-turn (and makes skipping safer than low-confidence wrong guesses).
- **Zero-confidence non-empty guesses:** Any non-empty guess counts as an attempt even when the model assigns `confidence=0.0` (e.g., general-knowledge guesses on globally famous figures like `PUTIN`), avoiding an extra arbitrary threshold setting.
- **General knowledge / memorization leak:** Pretrained LLM knowledge can answer broadly famous facts even without full-article reading (some of which a real person would also know). Measured via `python run.py --leak-test` (`outputs/leak_test.json`): `[avg no-reading solves per persona]`.
- **Uniform reading discipline & confidence calibration:** A real reader recalls partial gist, forgets details, and guesses opportunistically across beats; an LLM processes supplied text inside one context window with calibrated turn batching.
- **Human playtest:** `[brief notes after playing final-1, final-2, and final-3 yourself without editing them]`.
