# Inter-annotator agreement: `flagged_review`

Coders: **aj** vs **benji**. Decisions: n = 4. Both coders state a duty: n = 3.
All statistics use Step-1 (blind) labels except the Charlotin section (Step 2).
95% CIs: percentile, resampling decisions, 2000 replicates, seed 20261117.
This report describes agreement; it does not decide what happens next.

## Gate summary (D-016)

Rare-category rule uses both sides pooled for prevalence. `undefined resamples` = bootstrap resamples where the statistic was undefined (excluded from the CI).

| statistic | measure | value | 95% CI | threshold | n | prevalence | undefined resamples | result | note |
|---|---|---|---|---|---|---|---|---|---|
| Variable B level (none / check / read_or_quote) | kappa (unweighted) | 1.000 | [1.000, 1.000] | 0.7 | 4 |  | 129 of 2000 | **PASS** | kappa (unweighted) undefined in 129 of 2000 bootstrap resamples (6.5% > 5%); the CI uses only the defined resamples and may be optimistic |
| Variable A: fabricated | PABAK | 1.000 | [1.000, 1.000] | 0.7 | 4 | 100.0% | 0 of 2000 | **PASS** | pooled prevalence 100.0% below 10% (minority definition): PABAK used; review all 0 raw disagreement(s) (D-016) |
| Variable A: misrepresented | kappa | 1.000 | [1.000, 1.000] | 0.7 | 4 | 50.0% | 235 of 2000 | **PASS** | kappa undefined in 235 of 2000 bootstrap resamples (11.8% > 5%); the CI uses only the defined resamples and may be optimistic |
| Variable A: false_quote | kappa | 1.000 | [1.000, 1.000] | 0.7 | 4 | 75.0% | 605 of 2000 | **PASS** | kappa undefined in 605 of 2000 bootstrap resamples (30.2% > 5%); the CI uses only the defined resamples and may be optimistic |

## Variable B (maximum prescribed check)

n = 4. Unweighted kappa 1.000 [1.000, 1.000]; linear-weighted kappa 1.000 [1.000, 1.000]; raw agreement 100.0% (0 disagreements).
Confusion matrix: `confusion_variable_b_max.csv`.

3-level scale (none / check / read_or_quote; the scale the mismatch measure uses, D-041): unweighted kappa 1.000 [1.000, 1.000]; raw agreement 100.0% (0 disagreements). Confusion matrix: `confusion_variable_b_3level.csv`.

| check (any prescribed) | n | kappa | 95% CI | raw agreement | prevalence | PABAK |
|---|---|---|---|---|---|---|
| existence | 4 | 1.000 | [1.000, 1.000] | 100.0% | 75.0% | 1.000 |
| citation | 4 | undefined | n/a | 100.0% | 0.0% | 1.000 |
| support | 4 | 1.000 | [1.000, 1.000] | 100.0% | 50.0% | 1.000 |
| quotation | 4 | 1.000 | [1.000, 1.000] | 100.0% | 25.0% | 1.000 |
| exact set of checks | 4 | 1.000 | [1.000, 1.000] | 100.0% | | |

## Variable A (error categories found by the court)

| category | n | kappa | 95% CI | raw agreement | prevalence | PABAK | PABAK 95% CI | disagreements |
|---|---|---|---|---|---|---|---|---|
| fabricated | 4 | undefined | n/a | 100.0% | 100.0% | 1.000 | [1.000, 1.000] | 0 |
| misrepresented | 4 | 1.000 | [1.000, 1.000] | 100.0% | 50.0% | 1.000 | [1.000, 1.000] | 0 |
| false_quote | 4 | 1.000 | [1.000, 1.000] | 100.0% | 75.0% | 1.000 | [1.000, 1.000] | 0 |
| other | 4 | undefined | n/a | 100.0% | 0.0% | 1.000 | [1.000, 1.000] | 0 |
| cannot_determine | 4 | undefined | n/a | 100.0% | 0.0% | 1.000 | [1.000, 1.000] | 0 |
| exact set (all options) | 4 | 1.000 | [1.000, 1.000] | 100.0% | | | | 0 |

## Derived indicators

| indicator | population | n | kappa | 95% CI | raw agreement | prevalence |
|---|---|---|---|---|---|---|
| states_duty | all decisions (effective max B) | 4 | 1.000 | [1.000, 1.000] | 100.0% | 75.0% |
| mismatch | both state a duty (effective max B) | 3 | undefined | n/a | 100.0% | 0.0% |
| support_error | all decisions | 4 | 1.000 | [1.000, 1.000] | 100.0% | 75.0% |
| states_duty_raw | secondary: all decisions, raw max B | 4 | 1.000 | [1.000, 1.000] | 100.0% | 75.0% |
| mismatch_raw | secondary: both code a duty, raw max B | 3 | undefined | n/a | 100.0% | 0.0% |

Effective max B: a duty only *mentioned* (not imposed) counts as none_stated (mentioned_counts_as_duty = False; D-021d, D-028d). The `_raw` rows ignore that rule and are reported as secondary statistics only.

## Secondary fields

| field | population | n | kappa | 95% CI | raw agreement |
|---|---|---|---|---|---|
| b_explicitness | decisions where both sides code a duty (raw max B) | 3 | undefined | n/a | 100.0% |
| b_imposed_or_mentioned | decisions where both sides code a duty (raw max B) | 3 | undefined | n/a | 100.0% |
| b_duty_source | decisions where both sides code a duty (raw max B; exact set) | 3 | undefined | n/a | 100.0% |
| sanction_type | all decisions (exact set) | 4 | undefined | n/a | 100.0% |
| ai_disclosure_flag | all decisions | 4 | undefined | n/a | 100.0% |
| ai_tool_confirmed | all decisions | 4 | undefined | n/a | 100.0% |
| sanction_type = none | all decisions | 4 | undefined | n/a | 100.0% |
| sanction_type = warning_admonishment | all decisions | 4 | undefined | n/a | 100.0% |
| sanction_type = monetary | all decisions | 4 | undefined | n/a | 100.0% |
| sanction_type = fee_award | all decisions | 4 | undefined | n/a | 100.0% |
| sanction_type = referral_to_bar | all decisions | 4 | undefined | n/a | 100.0% |
| sanction_type = striking_filing | all decisions | 4 | undefined | n/a | 100.0% |
| sanction_type = dismissal | all decisions | 4 | undefined | n/a | 100.0% |
| sanction_type = other | all decisions | 4 | undefined | n/a | 100.0% |

## Restricted to decisions where both coders state a duty

n = 3.

| statistic | n | kappa | 95% CI | raw agreement |
|---|---|---|---|---|
| Variable B max (unweighted) | 3 | 1.000 | [1.000, 1.000] | 100.0% |
| Variable B max (linear-weighted) | 3 | 1.000 | [1.000, 1.000] | |
| Variable A: fabricated | 3 | undefined | n/a | 100.0% |
| Variable A: misrepresented | 3 | 1.000 | [1.000, 1.000] | 100.0% |
| Variable A: false_quote | 3 | 1.000 | [1.000, 1.000] | 100.0% |

## Charlotin labels (Step 2: accept / reject)

n = 4 decisions.

| category | both accept | one reject (retained) | both reject (overruled) | kappa on accept/reject | 95% CI | raw agreement |
|---|---|---|---|---|---|---|
| fabricated | 4 | 0 | 0 | undefined | n/a | 100.0% |
| misrepresented | 3 | 0 | 1 | 1.000 | [1.000, 1.000] | 100.0% |
| false_quote | 4 | 0 | 0 | undefined | n/a | 100.0% |

Bootstrap resamples with kappa undefined (of 2000): fabricated 2000; misrepresented 605; false_quote 2000.

Overrule rate: 1 of 12 decision-category pairs = 8.3% (D-011a trigger: more than 20%; reported, not enforced).

## Warnings

- a_cannot_determine: kappa undefined (both raters used a single identical category on all 4 items)
- a_fabricated: kappa undefined (both raters used a single identical category on all 4 items)
- a_other: kappa undefined (both raters used a single identical category on all 4 items)
- ai_disclosure_flag: kappa undefined (both raters used a single identical category on all 4 items)
- ai_tool_confirmed: kappa undefined (both raters used a single identical category on all 4 items)
- b_check_citation: kappa undefined (both raters used a single identical category on all 4 items)
- b_duty_source: kappa undefined (both raters used a single identical category on all 3 items)
- b_explicitness: kappa undefined (both raters used a single identical category on all 3 items)
- b_imposed_or_mentioned: kappa undefined (both raters used a single identical category on all 3 items)
- duty.a_fabricated: kappa undefined (both raters used a single identical category on all 3 items)
- duty_source_judge_words: kappa undefined (both raters used a single identical category on all 3 items)
- duty_source_quoted_rule: kappa undefined (both raters used a single identical category on all 3 items)
- mismatch: kappa undefined (both raters used a single identical category on all 3 items)
- mismatch_raw: kappa undefined (both raters used a single identical category on all 3 items)
- sanction_dismissal: kappa undefined (both raters used a single identical category on all 4 items)
- sanction_fee_award: kappa undefined (both raters used a single identical category on all 4 items)
- sanction_monetary: kappa undefined (both raters used a single identical category on all 4 items)
- sanction_none: kappa undefined (both raters used a single identical category on all 4 items)
- sanction_other: kappa undefined (both raters used a single identical category on all 4 items)
- sanction_referral_to_bar: kappa undefined (both raters used a single identical category on all 4 items)
- sanction_striking_filing: kappa undefined (both raters used a single identical category on all 4 items)
- sanction_type: kappa undefined (both raters used a single identical category on all 4 items)
- sanction_warning_admonishment: kappa undefined (both raters used a single identical category on all 4 items)
- Variable B level (none / check / read_or_quote): kappa (unweighted) undefined in 129 of 2000 bootstrap resamples (6.5% > 5%); the CI uses only the defined resamples and may be optimistic
- Variable A: misrepresented: kappa undefined in 235 of 2000 bootstrap resamples (11.8% > 5%); the CI uses only the defined resamples and may be optimistic
- Variable A: false_quote: kappa undefined in 605 of 2000 bootstrap resamples (30.2% > 5%); the CI uses only the defined resamples and may be optimistic

## Disagreements

`disagreements.csv` lists 0 decision x field rows, of which 0 need a resolution before `scripts/09_reconcile.py` will run. Core Variable A rows are resolved too: gold Variable A is the coders' agreed reading (`make reconcile`, D-049). Fill `resolution` with the agreed value (lists as JSON, e.g. ["existence","support"]; `NA` for empty; `=<coder_id>` to take that coder's value) and `resolution_rationale`.

## Notes

- Amended Step-1 records: aj 0, benji 0 (agreement uses blind records only).
