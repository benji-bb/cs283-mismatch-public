# LLM vs gold: run(s) `validation30_claude-sonnet-5-5_20261202T040531Z` on `validation30` (validation30)

Model claude-sonnet-5-5; prompt label_v3 sha256 931028874e5f...; rulebook sha256 8ac394c3b73d...; request settings sha256 9c1b6da29461...
Gold decisions: 30; compared (valid LLM label): 30; with an unresolved quote: 0 (kept in the primary comparison).

## Gate (D-016 thresholds plus coverage)

| statistic | measure | value | ci_low | ci_high | threshold | n | prevalence | result | n_boot_undefined | n_boot | boot_undefined_note | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Variable B level (none / check / read_or_quote) | kappa (unweighted) | 0.647 | 0.404 | 0.848 | 0.700 | 30 |  | FAIL | 0.000 | 2000.000 |  |  |
| Variable A: fabricated | kappa | 0.772 | 0.514 | 1.000 | 0.700 | 30 | 0.733 | PASS | 0.000 | 2000.000 |  |  |
| Variable A: misrepresented | kappa | 0.667 | 0.394 | 0.918 | 0.700 | 30 | 0.500 | FAIL | 0.000 | 2000.000 |  |  |
| Variable A: false_quote | kappa | 0.591 | 0.298 | 0.862 | 0.700 | 30 | 0.467 | FAIL | 0.000 | 2000.000 |  |  |
| LLM coverage of gold set | share with valid LLM label | 1.000 |  |  | 1.000 | 30 |  | PASS |  |  |  | 30 of 30 gold decisions have a valid LLM label |

**Overall: FAIL** (PASS only if every row passes; UNDEFINED counts as not passed).
This is the configured gate set; gate_latest.json was updated.

## Warnings

- a_other: kappa undefined (both raters used a single identical category on all 30 items)
- ai_disclosure_flag: kappa undefined (both raters used a single identical category on all 30 items)
- ai_tool_confirmed: kappa undefined (both raters used a single identical category on all 30 items)
- b_check_citation: kappa undefined (both raters used a single identical category on all 30 items)
- b_duty_source: kappa undefined (both raters used a single identical category on all 16 items)
- b_explicitness: kappa undefined (both raters used a single identical category on all 16 items)
- b_imposed_or_mentioned: kappa undefined (both raters used a single identical category on all 16 items)
- duty_source_judge_words: kappa undefined (both raters used a single identical category on all 16 items)
- duty_source_quoted_rule: kappa undefined (both raters used a single identical category on all 16 items)
- sanction_dismissal: kappa undefined (both raters used a single identical category on all 30 items)
- sanction_fee_award: kappa undefined (both raters used a single identical category on all 30 items)
- sanction_monetary: kappa undefined (both raters used a single identical category on all 30 items)
- sanction_none: kappa undefined (both raters used a single identical category on all 30 items)
- sanction_other: kappa undefined (both raters used a single identical category on all 30 items)
- sanction_referral_to_bar: kappa undefined (both raters used a single identical category on all 30 items)
- sanction_striking_filing: kappa undefined (both raters used a single identical category on all 30 items)
- sanction_type: kappa undefined (both raters used a single identical category on all 30 items)
- sanction_warning_admonishment: kappa undefined (both raters used a single identical category on all 30 items)

Full metrics: metrics.json. This report describes agreement; the gate file is what scripts/10 checks before the full run.
