# Crossword Creator Improvement Log

| Round | Date | Status | Playbook | Sports | Ent. | Current | Loss | Pred (S/E/C) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2026-12-21 | baseline | v1 | 4 | 7 | 5 | 2 | 3.38/3.78/3.98 |
| 2 | 2026-12-22 | rolled_back | v1 | 7 | 7 | 7 | 3 | 5.16/5.96/5.53 |
| 3 | 2026-12-23 | rolled_back | v1 | 6 | 7 | 7 | 2 | 5.51/5.80/6.13 |
| 4 | 2026-12-28 | rolled_back | v1 | 6 | 7 | 8 | 3 | 5.67/6.17/6.39 |
| 5 | 2026-12-29 | accepted | v2 | 6 | 8 | 7 | 3 | 5.75/6.36/6.66 |

## Round 1 (2026-12-21)
- **A/B Decision:** `baseline`
- **Diagnosis:** The sports_fan gave up early (4 solves) due to a cluster of non-sports body words (2D, 3D, 5D) hitting their 3-miss limit, while the entertainment_fan exceeded the target (7 solves) by easily picking up all headline words plus niche entertainment body words.
- **Proposed changes for next round (Round 2 A/B test):**
  - `[applied]` `topic_targets.sports` (set -> `4`): The sports_fan gave up because they encountered too many non-sports words in a row. Increasing the target helps prevent early give-up. | Expected: Increases the probability that the sports_fan hits a 'solved' word before reaching their 3-miss limit.
  - `[applied]` `difficulty_by_topic.entertainment` (set -> `4`): The entertainment_fan solved 7/8 words, including all body-only entertainment words, suggesting the current difficulty (3) is too easy for them. | Expected: Reduces the entertainment_fan's solve count toward the 5-6 range by making their niche topic words slightly harder to guess.

## Round 2 (2026-12-22)
- **A/B Decision (proposed in Round 1, tested in Round 2):** `rolled_back` — old=3 (v1) vs candidate=4 (v2)
- **Changes tested (proposed in Round 1):**
  - `topic_targets.sports` (set -> `4`)
  - `difficulty_by_topic.entertainment` (set -> `4`)
- **Diagnosis:** All three personas exceeded the target range (7 solved words each), indicating the puzzle was too easy across all topics. High headline visibility (6/8 words) and low difficulty settings for headlines made it trivial for non-specialists to solve cross-topic words.
- **Proposed changes for next round (Round 3 A/B test):**
  - `[applied]` `difficulty_by_visibility.headline` (set -> `3`): Headline words (e.g., BRITAIN, HMRC, MANAGER) were solved by all personas regardless of their interest, leading to scores of 7. | Expected: Increasing headline difficulty to 3 will make cross-topic solving harder, pushing personas back toward the 5-6 range.
  - `[applied]` `min_headline_answers` (set -> `3`): With 6 out of 8 words in headlines, the puzzle relies too much on surface-level news that all personas can solve easily. | Expected: Reducing the headline requirement will force more words into the body text, where solve rates for non-specialists are lower (0.17-0.33).

## Round 3 (2026-12-23)
- **A/B Decision (proposed in Round 2, tested in Round 3):** `rolled_back` — old=2 (v1) vs candidate=3 (v2)
- **Changes tested (proposed in Round 2):**
  - `difficulty_by_visibility.headline` (set -> `3`)
  - `min_headline_answers` (set -> `3`)
- **Diagnosis:** The entertainment_fan and current_affairs_fan both exceeded the target range (7 solves), while the sports_fan hit the upper limit (6 solves). This is primarily due to high headline visibility (6 of 8 words) and high cross-persona solve rates on headline clues, making the puzzle too easy for non-specialists.
- **Proposed changes for next round (Round 4 A/B test):**
  - `[applied]` `difficulty_by_topic.current_affairs` (set -> `4`): Current affairs clues (BARGAINS, JENSEN) were solved by almost everyone or the specialist easily. Increasing difficulty here helps prevent the current_affairs_fan from over-solving. | Expected: Should reduce the current_affairs_fan's solve count by making their niche words harder for them and others.
  - `[applied]` `word_selection_notes` (add_rule -> `Prioritize words that appear in the article body but NOT the headline to increase the challenge for non-specialist personas.`): With 6 of 8 words in the headline, the puzzle was too accessible to all personas. Shifting toward body-only words will utilize the lower solve rates for 'other_body' content. | Expected: Will lower the overall solve counts for all personas by reducing the number of 'easy' headline-based answers.

## Round 4 (2026-12-28)
- **A/B Decision (proposed in Round 3, tested in Round 4):** `rolled_back` — old=3 (v1) vs candidate=6 (v2)
- **Changes tested (proposed in Round 3):**
  - `difficulty_by_topic.current_affairs` (set -> `4`)
  - `word_selection_notes` (add_rule -> `Prioritize words that appear in the article body but NOT the headline to increase the challenge for non-specialist personas.`)
- **Diagnosis:** The puzzle was too easy for the entertainment and current affairs personas, who solved 7 and 8 words respectively. This is primarily because 6 out of 8 words were in headlines, which all personas solve at a very high rate (92-95%) regardless of their specialty. To increase difficulty and bring scores down to the 5-6 range, we need to reduce the reliance on headline-only information.
- **Proposed changes for next round (Round 5 A/B test):**
  - `[applied]` `min_headline_answers` (set -> `2`): Current headline density is too high (6/8), making the puzzle trivial for all personas. Reducing the minimum required headline words will force more body-only words. | Expected: Increases difficulty for non-specialists who have low solve rates (10-25%) for body-only words in other topics.
  - `[applied]` `word_selection_notes` (add_rule -> `Increase difficulty by selecting words that appear only once or twice in the article body (low frequency) when not in the headline.`): The entertainment and current affairs fans are currently solving body words at 80-88% efficiency; low frequency words will challenge them more. | Expected: Reduces the solve rate for body-only words, helping pull the 7 and 8 scores down toward the target of 6.

## Round 5 (2026-12-29)
- **A/B Decision (proposed in Round 4, tested in Round 5):** `accepted` — old=6 (v1) vs candidate=3 (v2)
- **Changes tested (proposed in Round 4):**
  - `min_headline_answers` (set -> `2`)
  - `word_selection_notes` (add_rule -> `Increase difficulty by selecting words that appear only once or twice in the article body (low frequency) when not in the headline.`)
- **Diagnosis:** Entertainment and current affairs personas are over-solving (7-8 words) because headline-based clues for these topics are too accessible to non-specialists, while the sports fan is on target.
- **Proposed changes (post-final-round notes — not tested, not applied to final_playbook.json):**
  - `[rejected]` `clue_style_rules` (add_rule -> `None`): Headline-based clues (e.g., LEEDS, EVERTON, REED) were solved by all personas regardless of interest, leading to scores of 7 and 8. | Expected: By removing the direct mention of the primary subject (e.g., 'Football club') in headline clues, non-specialists will find them harder to guess, reducing over-solving.
  - `[not tested, not applied]` `answer_length_min` (set -> `5`): Short 4-letter words like REED and NESO are statistically easier to guess or brute-force even for non-specialists. | Expected: Increasing the minimum length to 5 will reduce the number of trivial short-word solves that inflate scores for all personas.
