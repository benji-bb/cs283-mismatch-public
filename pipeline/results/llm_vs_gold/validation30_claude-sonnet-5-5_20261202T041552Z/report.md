# LLM vs gold: run(s) `validation30_claude-sonnet-5-5_20261202T041552Z` on `validation30` (validation30)

Model claude-sonnet-5-5; prompt label_v3 sha256 931028874e5f...; rulebook sha256 5b9d8792ee08...; request settings sha256 9c1b6da29461...
Gold decisions: 30; compared (valid LLM label): 30; with an unresolved quote: 0 (kept in the primary comparison).

## Gate (D-016 thresholds plus coverage)

| statistic | measure | value | ci_low | ci_high | threshold | n | prevalence | result | n_boot_undefined | n_boot | boot_undefined_note | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Variable B level (none / check / read_or_quote) | kappa (unweighted) | 0.750 | 0.539 | 0.947 | 0.700 | 30 |  | PASS | 0.000 | 2000.000 |  |  |
| Variable A: fabricated | kappa | 0.769 | 0.488 | 1.000 | 0.700 | 30 | 0.667 | PASS | 0.000 | 2000.000 |  |  |
| Variable A: misrepresented | kappa | 0.865 | 0.667 | 1.000 | 0.700 | 30 | 0.467 | PASS | 0.000 | 2000.000 |  |  |
| Variable A: false_quote | kappa | 0.733 | 0.457 | 0.933 | 0.700 | 30 | 0.433 | PASS | 0.000 | 2000.000 |  |  |
| LLM coverage of gold set | share with valid LLM label | 1.000 |  |  | 1.000 | 30 |  | PASS |  |  |  | 30 of 30 gold decisions have a valid LLM label |

**Overall: PASS** (PASS only if every row passes; UNDEFINED counts as not passed).
This is the configured gate set; gate_latest.json was updated.

## Warnings

- a_other: kappa undefined (both raters used a single identical category on all 30 items)
- ai_disclosure_flag: kappa undefined (both raters used a single identical category on all 30 items)
- ai_tool_confirmed: kappa undefined (both raters used a single identical category on all 30 items)
- b_check_citation: kappa undefined (both raters used a single identical category on all 30 items)
- b_duty_source: kappa undefined (both raters used a single identical category on all 18 items)
- b_explicitness: kappa undefined (both raters used a single identical category on all 18 items)
- b_imposed_or_mentioned: kappa undefined (both raters used a single identical category on all 18 items)
- duty_source_judge_words: kappa undefined (both raters used a single identical category on all 18 items)
- duty_source_quoted_rule: kappa undefined (both raters used a single identical category on all 18 items)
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
