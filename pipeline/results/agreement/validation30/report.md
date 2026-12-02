# Inter-annotator agreement: `validation30`

Coders: **aj** vs **benji**. Decisions: n = 30. Both coders state a duty: n = 18.
All statistics use Step-1 (blind) labels except the Charlotin section (Step 2).
95% CIs: percentile, resampling decisions, 2000 replicates, seed 20261117.
This report describes agreement; it does not decide what happens next.

## Gate summary (D-016)

Rare-category rule uses both sides pooled for prevalence. `undefined resamples` = bootstrap resamples where the statistic was undefined (excluded from the CI).

| statistic | measure | value | 95% CI | threshold | n | prevalence | undefined resamples | result | note |
|---|---|---|---|---|---|---|---|---|---|
| Variable B level (none / check / read_or_quote) | kappa (unweighted) | 0.507 | [0.264, 0.745] | 0.7 | 30 |  | 0 of 2000 | **FAIL** |  |
| Variable A: fabricated | kappa | 0.603 | [0.286, 0.870] | 0.7 | 30 | 71.7% | 0 of 2000 | **FAIL** |  |
| Variable A: misrepresented | kappa | 0.733 | [0.459, 0.933] | 0.7 | 30 | 46.7% | 0 of 2000 | **PASS** |  |
| Variable A: false_quote | kappa | 0.800 | [0.557, 1.000] | 0.7 | 30 | 45.0% | 0 of 2000 | **PASS** |  |

## Variable B (maximum prescribed check)

n = 30. Unweighted kappa 0.450 [0.208, 0.670]; linear-weighted kappa 0.612 [0.398, 0.791]; raw agreement 60.0% (12 disagreements).
Confusion matrix: `confusion_variable_b_max.csv`.

3-level scale (none / check / read_or_quote; the scale the mismatch measure uses, D-041): unweighted kappa 0.507 [0.264, 0.745]; raw agreement 66.7% (10 disagreements). Confusion matrix: `confusion_variable_b_3level.csv`.

| check (any prescribed) | n | kappa | 95% CI | raw agreement | prevalence | PABAK |
|---|---|---|---|---|---|---|
| existence | 30 | 0.534 | [0.182, 0.841] | 80.0% | 70.0% | 0.600 |
| citation | 30 | undefined | n/a | 100.0% | 0.0% | 1.000 |
| support | 30 | 0.462 | [0.171, 0.757] | 76.7% | 28.3% | 0.533 |
| quotation | 30 | 0.630 | [-0.047, 1.000] | 93.3% | 10.0% | 0.867 |
| exact set of checks | 30 | 0.409 | [0.179, 0.628] | 56.7% | | |

## Variable A (error categories found by the court)

| category | n | kappa | 95% CI | raw agreement | prevalence | PABAK | PABAK 95% CI | disagreements |
|---|---|---|---|---|---|---|---|---|
| fabricated | 30 | 0.603 | [0.286, 0.870] | 83.3% | 71.7% | 0.667 | [0.400, 0.933] | 5 |
| misrepresented | 30 | 0.733 | [0.459, 0.933] | 86.7% | 46.7% | 0.733 | [0.467, 0.933] | 4 |
| false_quote | 30 | 0.800 | [0.557, 1.000] | 90.0% | 45.0% | 0.800 | [0.533, 1.000] | 3 |
| other | 30 | undefined | n/a | 100.0% | 0.0% | 1.000 | [1.000, 1.000] | 0 |
| cannot_determine | 30 | 0.468 | [0.000, 0.831] | 83.3% | 18.3% | 0.667 | [0.400, 0.933] | 5 |
| exact set (all options) | 30 | 0.752 | [0.562, 0.914] | 80.0% | | | | 6 |

## Derived indicators

| indicator | population | n | kappa | 95% CI | raw agreement | prevalence |
|---|---|---|---|---|---|---|
| states_duty | all decisions (effective max B) | 30 | 0.534 | [0.182, 0.841] | 80.0% | 70.0% |
| mismatch | both state a duty (effective max B) | 18 | 0.684 | [0.000, 1.000] | 88.9% | 22.2% |
| support_error | all decisions | 30 | 0.800 | [0.557, 1.000] | 90.0% | 55.0% |
| states_duty_raw | secondary: all decisions, raw max B | 30 | 0.534 | [0.182, 0.841] | 80.0% | 70.0% |
| mismatch_raw | secondary: both code a duty, raw max B | 18 | 0.684 | [0.000, 1.000] | 88.9% | 22.2% |

Effective max B: a duty only *mentioned* (not imposed) counts as none_stated (mentioned_counts_as_duty = False; D-021d, D-028d). The `_raw` rows ignore that rule and are reported as secondary statistics only.

## Secondary fields

| field | population | n | kappa | 95% CI | raw agreement |
|---|---|---|---|---|---|
| b_explicitness | decisions where both sides code a duty (raw max B) | 18 | undefined | n/a | 100.0% |
| b_imposed_or_mentioned | decisions where both sides code a duty (raw max B) | 18 | undefined | n/a | 100.0% |
| b_duty_source | decisions where both sides code a duty (raw max B; exact set) | 18 | undefined | n/a | 100.0% |
| sanction_type | all decisions (exact set) | 30 | undefined | n/a | 100.0% |
| ai_disclosure_flag | all decisions | 30 | undefined | n/a | 100.0% |
| ai_tool_confirmed | all decisions | 30 | undefined | n/a | 100.0% |
| sanction_type = none | all decisions | 30 | undefined | n/a | 100.0% |
| sanction_type = warning_admonishment | all decisions | 30 | undefined | n/a | 100.0% |
| sanction_type = monetary | all decisions | 30 | undefined | n/a | 100.0% |
| sanction_type = fee_award | all decisions | 30 | undefined | n/a | 100.0% |
| sanction_type = referral_to_bar | all decisions | 30 | undefined | n/a | 100.0% |
| sanction_type = striking_filing | all decisions | 30 | undefined | n/a | 100.0% |
| sanction_type = dismissal | all decisions | 30 | undefined | n/a | 100.0% |
| sanction_type = other | all decisions | 30 | undefined | n/a | 100.0% |

## Restricted to decisions where both coders state a duty

n = 18.

| statistic | n | kappa | 95% CI | raw agreement |
|---|---|---|---|---|
| Variable B max (unweighted) | 18 | 0.486 | [0.176, 0.787] | 66.7% |
| Variable B max (linear-weighted) | 18 | 0.577 | [0.278, 0.836] | |
| Variable A: fabricated | 18 | 0.769 | [0.000, 1.000] | 94.4% |
| Variable A: misrepresented | 18 | 0.886 | [0.611, 1.000] | 94.4% |
| Variable A: false_quote | 18 | 0.880 | [0.578, 1.000] | 94.4% |

## Charlotin labels (Step 2: accept / reject)

n = 30 decisions.

| category | both accept | one reject (retained) | both reject (overruled) | kappa on accept/reject | 95% CI | raw agreement |
|---|---|---|---|---|---|---|
| fabricated | 25 | 2 | 3 | 0.712 | [0.000, 1.000] | 93.3% |
| misrepresented | 24 | 3 | 3 | 0.609 | [-0.034, 1.000] | 90.0% |
| false_quote | 25 | 1 | 4 | 0.870 | [0.474, 1.000] | 96.7% |

Bootstrap resamples with kappa undefined (of 2000): fabricated 10; misrepresented 5; false_quote 7.

Overrule rate: 10 of 90 decision-category pairs = 11.1% (D-011a trigger: more than 20%; reported, not enforced).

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

## Disagreements

`disagreements.csv` lists 41 decision x field rows, of which 25 need a resolution before `scripts/09_reconcile.py` will run. Core Variable A rows are resolved too: gold Variable A is the coders' agreed reading (`make reconcile`, D-049). Fill `resolution` with the agreed value (lists as JSON, e.g. ["existence","support"]; `NA` for empty; `=<coder_id>` to take that coder's value) and `resolution_rationale`.

## Notes

- Amended Step-1 records: aj 0, benji 2 (agreement uses blind records only).
- D-042: gate and gold on validation30 (+ top-ups); pilot20 is calibration only.
- D-011c top-up rule: both coders state a duty in 18 of 30 decisions (rule: fewer than 25 -> top-up): a top-up IS indicated. Reported, not enforced; the gold-set count after reconciliation may differ slightly.
- D-011a overrule rate: decided on validation30 + top-ups; see the Charlotin section.
