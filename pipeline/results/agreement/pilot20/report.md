# Inter-annotator agreement: `pilot20`

Coders: **aj** vs **benji**. Decisions: n = 20. Both coders state a duty: n = 10.
All statistics use Step-1 (blind) labels except the Charlotin section (Step 2).
95% CIs: percentile, resampling decisions, 2000 replicates, seed 20261117.
This report describes agreement; it does not decide what happens next.

## Gate summary (D-016)

Rare-category rule uses both sides pooled for prevalence. `undefined resamples` = bootstrap resamples where the statistic was undefined (excluded from the CI).

| statistic | measure | value | 95% CI | threshold | n | prevalence | undefined resamples | result | note |
|---|---|---|---|---|---|---|---|---|---|
| Variable B level (none / check / read_or_quote) | kappa (unweighted) | 0.144 | [-0.181, 0.467] | 0.7 | 20 |  | 0 of 2000 | **FAIL** |  |
| Variable A: fabricated | kappa | 0.091 | [-0.296, 0.483] | 0.7 | 20 | 70.0% | 0 of 2000 | **FAIL** |  |
| Variable A: misrepresented | kappa | 0.286 | [-0.170, 0.694] | 0.7 | 20 | 57.5% | 0 of 2000 | **FAIL** |  |
| Variable A: false_quote | kappa | 0.783 | [0.419, 1.000] | 0.7 | 20 | 35.0% | 0 of 2000 | **PASS** |  |

## Variable B (maximum prescribed check)

n = 20. Unweighted kappa -0.063 [-0.267, 0.149]; linear-weighted kappa 0.195 [-0.132, 0.470]; raw agreement 20.0% (16 disagreements).
Confusion matrix: `confusion_variable_b_max.csv`.

3-level scale (none / check / read_or_quote; the scale the mismatch measure uses, D-041): unweighted kappa 0.144 [-0.181, 0.467]; raw agreement 45.0% (11 disagreements). Confusion matrix: `confusion_variable_b_3level.csv`.

| check (any prescribed) | n | kappa | 95% CI | raw agreement | prevalence | PABAK |
|---|---|---|---|---|---|---|
| existence | 20 | 0.588 | [0.211, 0.900] | 80.0% | 40.0% | 0.600 |
| citation | 20 | 0.000 | [-0.414, 0.400] | 50.0% | 45.0% | 0.000 |
| support | 20 | 0.029 | [-0.392, 0.417] | 50.0% | 45.0% | 0.000 |
| quotation | 20 | -0.136 | [-0.250, 0.000] | 75.0% | 12.5% | 0.500 |
| exact set of checks | 20 | 0.020 | [-0.099, 0.149] | 15.0% | | |

## Variable A (error categories found by the court)

| category | n | kappa | 95% CI | raw agreement | prevalence | PABAK | PABAK 95% CI | disagreements |
|---|---|---|---|---|---|---|---|---|
| fabricated | 20 | 0.091 | [-0.296, 0.483] | 60.0% | 70.0% | 0.200 | [-0.200, 0.600] | 8 |
| misrepresented | 20 | 0.286 | [-0.170, 0.694] | 65.0% | 57.5% | 0.300 | [-0.100, 0.700] | 7 |
| false_quote | 20 | 0.783 | [0.419, 1.000] | 90.0% | 35.0% | 0.800 | [0.500, 1.000] | 2 |
| other | 20 | 0.079 | [-0.231, 0.445] | 65.0% | 22.5% | 0.300 | [-0.100, 0.700] | 7 |
| cannot_determine | 20 | -0.071 | [-0.167, 0.000] | 85.0% | 7.5% | 0.700 | [0.400, 1.000] | 3 |
| exact set (all options) | 20 | 0.320 | [0.114, 0.520] | 40.0% | | | | 12 |

## Derived indicators

| indicator | population | n | kappa | 95% CI | raw agreement | prevalence |
|---|---|---|---|---|---|---|
| states_duty | all decisions (effective max B) | 20 | 0.222 | [-0.222, 0.625] | 65.0% | 67.5% |
| mismatch | both state a duty (effective max B) | 10 | -0.316 | [-0.600, 0.000] | 50.0% | 25.0% |
| support_error | all decisions | 20 | 0.286 | [-0.190, 0.692] | 70.0% | 70.0% |
| states_duty_raw | secondary: all decisions, raw max B | 20 | 0.294 | [-0.200, 0.692] | 70.0% | 70.0% |
| mismatch_raw | secondary: both code a duty, raw max B | 11 | -0.279 | [-0.522, 0.000] | 54.5% | 22.7% |

Effective max B: a duty only *mentioned* (not imposed) counts as none_stated (mentioned_counts_as_duty = False; D-021d, D-028d). The `_raw` rows ignore that rule and are reported as secondary statistics only.

## Secondary fields

| field | population | n | kappa | 95% CI | raw agreement |
|---|---|---|---|---|---|
| b_explicitness | decisions where both sides code a duty (raw max B) | 11 | 0.621 | [0.000, 1.000] | 81.8% |
| b_imposed_or_mentioned | decisions where both sides code a duty (raw max B) | 11 | 0.000 | [0.000, 0.000] | 90.9% |
| b_duty_source | decisions where both sides code a duty (raw max B; exact set) | 11 | -0.065 | [-0.455, 0.220] | 18.2% |
| sanction_type | all decisions (exact set) | 20 | 0.261 | [0.082, 0.451] | 30.0% |
| ai_disclosure_flag | all decisions | 20 | -0.100 | [-0.500, 0.300] | 45.0% |
| ai_tool_confirmed | all decisions | 20 | 0.649 | [0.000, 1.000] | 95.0% |
| sanction_type = none | all decisions | 20 | 0.146 | [0.000, 0.500] | 65.0% |
| sanction_type = warning_admonishment | all decisions | 20 | 0.571 | [0.000, 1.000] | 85.0% |
| sanction_type = monetary | all decisions | 20 | 0.583 | [0.000, 1.000] | 85.0% |
| sanction_type = fee_award | all decisions | 20 | 0.000 | [0.000, 0.000] | 95.0% |
| sanction_type = referral_to_bar | all decisions | 20 | 0.828 | [0.055, 1.000] | 95.0% |
| sanction_type = striking_filing | all decisions | 20 | 0.615 | [0.000, 1.000] | 90.0% |
| sanction_type = dismissal | all decisions | 20 | 0.000 | [0.000, 0.000] | 80.0% |
| sanction_type = other | all decisions | 20 | 0.028 | [-0.290, 0.474] | 65.0% |

## Restricted to decisions where both coders state a duty

n = 10.

| statistic | n | kappa | 95% CI | raw agreement |
|---|---|---|---|---|
| Variable B max (unweighted) | 10 | -0.406 | [-0.592, -0.043] | 10.0% |
| Variable B max (linear-weighted) | 10 | -0.316 | [-0.486, -0.000] | |
| Variable A: fabricated | 10 | -0.190 | [-0.500, 0.000] | 50.0% |
| Variable A: misrepresented | 10 | 0.211 | [-0.320, 1.000] | 70.0% |
| Variable A: false_quote | 10 | 0.800 | [0.286, 1.000] | 90.0% |

## Charlotin labels (Step 2: accept / reject)

n = 20 decisions.

| category | both accept | one reject (retained) | both reject (overruled) | kappa on accept/reject | 95% CI | raw agreement |
|---|---|---|---|---|---|---|
| fabricated | 17 | 3 | 0 | -0.071 | [-0.167, 0.000] | 85.0% |
| misrepresented | 13 | 7 | 0 | -0.094 | [-0.251, 0.000] | 65.0% |
| false_quote | 18 | 2 | 0 | 0.000 | [0.000, 0.000] | 90.0% |

Bootstrap resamples with kappa undefined (of 2000): fabricated 82; misrepresented 1; false_quote 253.

Overrule rate: 0 of 60 decision-category pairs = 0.0% (D-011a trigger: more than 20%; reported, not enforced).

## Disagreements

`disagreements.csv` lists 100 decision x field rows, of which 83 need a resolution before `scripts/09_reconcile.py` will run. Core Variable A rows are for review only (gold A comes from the overrule rule, D-010). Fill `resolution` with the agreed value (lists as JSON, e.g. ["existence","support"]; `NA` for empty; `=<coder_id>` to take that coder's value) and `resolution_rationale`.

## Notes

- Amended Step-1 records: aj 0, benji 0 (agreement uses blind records only).
- D-042: pilot20 is calibration only (not gold, not part of the gate); this report is reported as the failed pilot.
