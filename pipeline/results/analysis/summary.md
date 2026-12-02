# Analysis summary

> **WARNING: court-level control dropped** in the regression for: hand-coded only (the model with court level could not be estimated (see message)). Those models estimate mismatch ~ time only (D-028c).

Labelled decisions by source: gold n = 29, llm n = 496, flagged_review n = 4.
Duty-stating decisions (main analysis population): n = 268. A duty only mentioned (not imposed) counts as none_stated (mentioned_counts_as_duty = False; D-021d, D-028d).

## Attrition

| step | rule | n_in | n_removed | n_out | reason |
|---|---|---|---|---|---|
| 1_us | country column contains the configured US value (';'-separated tokens) | 2306 | 740 | 1566 | decision not from a US court |
| 2_lawyer | any listed party is a configured lawyer role (exact token match; D-014) | 1566 | 945 | 621 | no lawyer among listed parties |
| 3_court_scope | court_system not in filters.exclude_court_systems (D-012) | 621 | 17 | 604 | non-judicial body (agency, arbitration or bar discipline), out of scope [non_judicial: 17] |
| 4_text_retrievable | decision text fetched and extracted with quality_flag in sampling.readable_flags | 604 | 56 | 548 | no decision text: source is a web page/blog (no CourtListener token): 41; no decision text: no source link (no CourtListener token): 15 |
| 4b_english_text | removes low-quality texts whose rules include likely_non_english (English vs Spanish stopword check; D-029c) | 548 | 2 | 546 | low-quality text whose rules include likely_non_english (stopword check; D-029c): 2 |
| coded | decision has final labels in the analysis table | 546 | 3 | 543 | not (yet) coded, or text not retrievable (see earlier steps) |
| in_scope | not excluded under rulebook S1 (a court ruling about errors in a lawyer's filing; D-045) | 543 | 14 | 529 | not a court ruling about a lawyer's filing (gold: both coders; LLM: its S1 answer) |
| states_duty | effective max Variable B is not none_stated (only imposed duties count; D-028d) | 529 | 261 | 268 | court states no verification duty (coded none_stated: 261; duty only mentioned, not imposed: 0) |

Courts leaving the duty implicit (D-036, [duty_implied_only]): 224 of n = 261 decisions coded none_stated are tagged `[duty_implied_only]` (descriptive count, no test). Derivative decisions (`[derivative_decision]`, rulebook S2): 7 of n = 529 coded decisions.

## Main result

- Mismatch rate: 29.5% (95% Wilson CI 24.3% to 35.2%; k = 79, n = 268).
- Restricted mismatch rate (among decisions with misrepresented/false_quote): 39.9% (95% Wilson CI 33.3% to 46.8%; k = 79, n = 198).

## Cross-tabulation (error category x max prescribed check; counts)

| error_category | none_stated | existence | citation | support | quotation | total_states_duty | total |
|---|---|---|---|---|---|---|---|
| fabricated | 144 | 89 | 0 | 92 | 24 | 205 | 349 |
| misrepresented | 118 | 62 | 0 | 68 | 20 | 150 | 268 |
| false_quote | 101 | 51 | 0 | 63 | 29 | 143 | 244 |
| misrepresented or false_quote | 160 | 79 | 0 | 88 | 31 | 198 | 358 |
| fabricated only (no misrepresented/false_quote) | 57 | 30 | 0 | 22 | 2 | 54 | 111 |
| other | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cannot_determine | 44 | 11 | 0 | 2 | 3 | 16 | 60 |
| all decisions | 261 | 120 | 0 | 112 | 36 | 268 | 529 |

Rows overlap (a decision can have several categories); `all decisions` counts each once. `none_stated` is outside the main analysis.

## Trend

Periods: quarters 2023-2026. Merging rule (D-028b): if either quarter of a half-year (Q1+Q2 or Q3+Q4) has fewer than 20 duty-stating decisions, BOTH quarters are merged into that half-year, so a quarter can be merged because its partner is small and periods never overlap. `low_n` marks periods still below the minimum after merging.

| period | n | low_n | k_support_error | share_support_error | k_existence_or_citation_only | share_existence_or_citation_only | k_mismatch | share_mismatch |
|---|---|---|---|---|---|---|---|---|
| 2023H1 | 1 | True | 1 | 1.000 | 0 | 0.000 | 0 | 0.000 |
| 2023H2 | 1 | True | 1 | 1.000 | 1 | 1.000 | 1 | 1.000 |
| 2024H1 | 3 | True | 1 | 0.333 | 2 | 0.667 | 1 | 0.333 |
| 2024H2 | 4 | True | 4 | 1.000 | 1 | 0.250 | 1 | 0.250 |
| 2025H1 | 17 | True | 9 | 0.529 | 7 | 0.412 | 6 | 0.353 |
| 2025Q3 | 31 | False | 26 | 0.839 | 13 | 0.419 | 11 | 0.355 |
| 2025Q4 | 52 | False | 40 | 0.769 | 22 | 0.423 | 14 | 0.269 |
| 2026Q1 | 46 | False | 33 | 0.717 | 15 | 0.326 | 5 | 0.109 |
| 2026Q2 | 57 | False | 43 | 0.754 | 29 | 0.509 | 21 | 0.368 |
| 2026H2 | 56 | False | 40 | 0.714 | 30 | 0.536 | 19 | 0.339 |

### Logistic regression: mismatch ~ time (quarters) + court level

Configured reference court level: `trial` (D-028c). Each model below states the reference it actually used.

**main** (reference court level: `trial`) (n = 268, events = 79): `y ~ t + C(court_level_ctl, Treatment(reference='trial'))`
- Intercept: coef -0.987 (95% CI -2.480 to 0.506), OR 0.373, p = 0.195
- C(court_level_ctl, Treatment(reference='trial'))[T.appellate]: coef 0.188 (95% CI -0.426 to 0.802), OR 1.207, p = 0.549
- C(court_level_ctl, Treatment(reference='trial'))[T.unknown]: coef 0.241 (95% CI -1.002 to 1.483), OR 1.272, p = 0.704
- t: coef 0.005 (95% CI -0.120 to 0.130), OR 1.005, p = 0.94

**hand-coded only** **[court-level control dropped]** (no court-level term) (n = 19, events = 3): `y ~ t`. model 'y ~ t + C(court_level_ctl, Treatment(reference='trial'))' not estimable (ConvergenceWarning: Maximum Likelihood optimization failed to converge. Check mle_retvals); few events per parameter (3 events, 1 predictors): interpret with caution
- Intercept: coef 0.945 (95% CI -2.881 to 4.771), OR 2.572, p = 0.628
- t: coef -0.258 (95% CI -0.638 to 0.122), OR 0.773, p = 0.184

**courts present throughout** (reference court level: `trial`) (n = 158, events = 43): `y ~ t + C(court_level_ctl, Treatment(reference='trial'))`
- Intercept: coef -0.417 (95% CI -2.442 to 1.608), OR 0.659, p = 0.687
- C(court_level_ctl, Treatment(reference='trial'))[T.appellate]: coef -0.901 (95% CI -2.443 to 0.641), OR 0.406, p = 0.252
- C(court_level_ctl, Treatment(reference='trial'))[T.unknown]: coef -0.693 (95% CI -2.874 to 1.488), OR 0.500, p = 0.533
- t: coef -0.041 (95% CI -0.213 to 0.131), OR 0.960, p = 0.638

## Robustness

| variant | definition | rate | 95% CI | k | n | note |
|---|---|---|---|---|---|---|
| main | A has misrepresented/false_quote AND max B in {existence, citation}; duty-stating decisions | 29.5% | 24.3% to 35.2% | 79 | 268 |  |
| restricted | same, among duty-stating decisions with misrepresented/false_quote | 39.9% | 33.3% to 46.8% | 79 | 198 |  |
| hand-coded only | main definition, source = gold | 15.8% | 5.5% to 37.6% | 3 | 19 |  |
| trial courts | main definition, court_level = trial | 28.3% | 22.4% to 35.0% | 54 | 191 |  |
| appellate courts | main definition, court_level = appellate | 32.3% | 22.2% to 44.4% | 21 | 65 |  |
| courts present throughout | main definition, courts with decisions in every year [2025, 2026] | 27.2% | 20.9% to 34.6% | 43 | 158 | 53 courts |
| excluding LLM labels with unresolved Variable B evidence | main definition, rows whose Variable B is an LLM label with b_unresolved dropped (source llm, or flagged_review taking B from the LLM) | 28.9% | 23.8% to 34.7% | 77 | 266 | 2 duty-stating decision(s) dropped |
| excluding derivative decisions ([derivative_decision], D-036) | main definition, decisions tagged [derivative_decision] (rulebook S2) dropped | 29.9% | 24.7% to 35.7% | 79 | 264 | 4 duty-stating decision(s) dropped |
| mentioned duties count as duties (raw B) | main definition on raw max B: a duty only mentioned (not imposed) counts as a duty | 29.5% | 24.3% to 35.2% | 79 | 268 | 0 mentioned-only decision(s) added back |
| Charlotin 'Alleged' rows excluded | main definition, Charlotin Alleged != Yes | 29.5% | 24.3% to 35.2% | 79 | 268 | 0 Alleged duty-stating decision(s) dropped |
| stretch: none_stated as mismatch | all coded decisions; none_stated counts as mismatch | 64.3% | 60.1% to 68.2% | 340 | 529 |  |
| stretch: none_stated as mismatch, restricted | decisions with misrepresented/false_quote; none_stated counts as mismatch | 66.8% | 61.7% to 71.4% | 239 | 358 |  |
| stretch: strict (explicit duties only) | main definition; inferred duties treated as none_stated | undefined |  | 0 | 0 | 268 inferred-duty decisions dropped |
| stretch: lenient (explicit + inferred) | same as main | 29.5% | 24.3% to 35.2% | 79 | 268 |  |
| stretch: catch-matrix | mismatch unless every core error is caught by a prescribed check | 55.6% | 49.6% to 61.4% | 149 | 268 |  |
| stretch: mixed-party rows excluded | main definition, party_mixed = False | 29.4% | 24.3% to 35.2% | 78 | 265 |  |

### Trend, courts present in every year [2025, 2026]

| period | n | k_mismatch | share_mismatch |
|---|---|---|---|
| 2023H1 | 1 | 0 | 0.000 |
| 2023H2 | 1 | 1 | 1.000 |
| 2024H2 | 1 | 0 | 0.000 |
| 2025H1 | 10 | 4 | 0.400 |
| 2025H2 | 60 | 18 | 0.300 |
| 2026Q1 | 32 | 4 | 0.125 |
| 2026Q2 | 26 | 7 | 0.269 |
| 2026H2 | 27 | 9 | 0.333 |

## Notes

- COURT-LEVEL CONTROL DROPPED in: hand-coded only (the model with court level could not be estimated (see message))
- 9 decision(s) are tagged [duty_implied_only] but their final Variable B is not none_stated (the tag applies only to none_stated); check the tags.
