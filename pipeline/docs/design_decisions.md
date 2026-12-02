# Design decisions

Research-design decisions that shape the data, labels, gates and results, including every deviation from the pre-registered plan. Code and `config/config.yaml` cite these IDs (e.g. `D-042`, `D-011a`). IDs are not contiguous: tooling and logistics entries are omitted.

## Data and scope

### D-003: Raw decision PDFs are not in git
Downloaded PDFs are gitignored and re-fetchable via a SHA-256 manifest. The Charlotin snapshot, the manifest and extracted text of sampled decisions are committed.

### D-012: Court scope
Federal, state and territorial courts are included. The 17 non-judicial rows (agencies, arbitration, bar discipline) are dropped as a separate attrition step.

### D-013: Charlotin item-type mapping
For Case Law, Legal Norm and Doctrinal Work subtypes, items map by prefix: Fabricated → fabricated, Misrepresented → misrepresented, False Quotes → false_quote. Exhibits & Submissions (factual record), "Other" subtypes and Outdated Advice (overturned case law, repealed law) map to other. Fabricated statutes therefore count as fabricated. An unknown type string stops the pipeline.

### D-014: Lawyer filer rule
A row is included if any listed party is a lawyer role (Lawyer, Governement Lawyer in Charlotin's spelling, Prosecutor, Federal Defender; exact token match). The 7 mixed-party rows are included, flagged `party_mixed`, and dropped in a robustness check.

### D-015: Text source
Charlotin-hosted PDFs (544 of 604 in-scope rows) plus 4 external PDFs. Web-page sources and rows with no link are logged in attrition as "text not retrievable".

### D-026: Text quality and non-English decisions
Texts below 400 characters per page or with a non-dictionary-token share above 0.45 are rated `low`, and only `ok` texts are readable. Non-English decisions are excluded as unusable text (see D-029c). The sampling seed is 20261118, and no sample is drawn from fewer than 300 readable decisions.

### D-029: Data-layer rules
- **D-029a** Sample files show coders only non-Charlotin metadata. Strata, which encode Charlotin's error profile, are kept in separate files the coding app refuses to open, keeping Step 1 blind to Charlotin.
- **D-029c** Non-English detection compares Spanish and English stopword shares on texts of at least 200 tokens, with its own attrition row (`4b_english_text`).
- **D-029d** The number of texts rated `low` by the characters-per-page rule alone is reported.
- **D-029b, D-029e** Reproducibility and fetching safeguards: top-up draws take an explicit batch number; failed HTTP responses are never cached.
- **D-029f** Removed. It covered the maintenance window of an optional CourtListener API fallback, which was never used (no token, no API request) and has been deleted from the pipeline. Generic per-host blackout support remains in `http.py`.

## Sampling

### D-017: Validation strata
Strata are year bucket (2023–24 / 2025 / 2026) × court system (federal / state, with territorial grouped with state) × Charlotin error profile (any misrepresented or false-quote item / fabricated only / none). Allocation is proportional with at least one per non-empty stratum and no oversampling (no weights).

### D-038: 50 hand-coded decisions: pilot20 + validation30
The coders had time for about 50 decisions each, not the planned 70 (pilot20 + validation50). Pilot20 (simple random sample) was coded first; `validation30` is a deterministic stratified subsample of validation50 (RNG stream `[seed, 3]`). The pre-gate LLM pilot and its settings comparisons (D-024a, D-024b) were dropped, since tuning on gold decisions would leak. Pooling both sets as the gate and gold set is superseded by D-042.

### D-042: Gate and gold on validation30 alone; pilot20 is calibration only
The human agreement gate, the D-011a overrule trigger, the D-011c top-up rule, the gold set and the LLM gate all use validation30 (plus any top-up sets). Pilot20 used the old instrument and failed agreement (D-039); its agreement is reported but it is not gold. This matches the pre-registered role of the pilot and was decided before validation30 coding. Cost: n = 30 and wider confidence intervals.

## Coding instrument and blinding

### D-036: Derivative decisions and implied duties
Later proceedings about an earlier AI sanction are coded as usual, tagged `[derivative_decision]`, and excluded in a robustness check. A duty is never inferred from the errors (that would be circular); such decisions are `none_stated`, tagged `[duty_implied_only]`, and counted.

### D-039: Pilot agreement failed (first human gate failure)
Pilot20 agreement under codebook v0.3 was far below the gate: Variable B maximum level kappa −0.06 (raw agreement 4/20); fabricated 0.09, misrepresented 0.29, false_quote 0.78. The disagreements reflected rule gaps, not noise. Neither the pilot labels nor the 0.7 threshold were changed.

### D-041: Simple coding form and a 3-level Variable B gate
The instrument was cut to what the mismatch measure needs (`docs/rulebook.md`): S1 exclude, S2 derivative; A1–A3 fabricated / misrepresented / false quote, each Yes backed by a court sentence; B1 duty sentence applied to this lawyer, B2 read/support, B3 quotations. Level: none < check < read < quote (existence vs citation merged); unused fields dropped. The Variable B gate uses none / check / read_or_quote, the scale the mismatch measure uses; 5-level kappa is still reported.

### D-044: One instrument for humans and the LLM
The shared part of the rulebook is the LLM's system prompt word for word (`label_v3`); the LLM answers the same questions, and its answers become records through the same function as the coders'. Evidence for both is whole verbatim sentences without "...". LLM-only rules (e.g. D-033b's `[excerpts_insufficient]` tag) were dropped.

## Agreement and gold

### D-010: Gold Variable A from the overrule rule (pre-registered)
Gold Variable A was to come only from the overrule rule: a Charlotin label stands unless both coders reject it. Replaced by D-049; the overrule log is still reported.

### D-011: Pre-registered fallback rules
- **D-011a** If more than 20% of decision–category pairs are overruled, Charlotin labels are deemed unreliable and Variable A is set by both coders' discussion. Not triggered (11.1%); discussion mode was adopted anyway under D-049.
- **D-011b** If the human gate fails twice: collapse distinctions that do not affect the mismatch indicator and/or drop a failing category, and report the agreement reached as a limitation. Applied in D-046.
- **D-011c** If fewer than ~25 gate decisions state a duty, add duty-stating top-up decisions. Reported, not enforced.
- **D-011d** If the LLM gate fails, hand-code 100–150 decisions with both coders. Not applied; replaced by one rulebook revision and a re-gate (D-047).

### D-016: Gate thresholds
Each Variable A category must reach Cohen's kappa ≥ 0.7. Rare categories use PABAK ≥ 0.7 with raw disagreements reviewed. Variable B uses unweighted kappa on the maximum level (on the 3-level scale since D-041). The same rules apply to LLM vs gold.

### D-021: Statistical rules
- **D-021a** The PABAK rule applies when minority prevalence min(p, 1−p) < 10% (see D-034).
- **D-021d** A duty the decision only mentions, without applying it, counts as `none_stated`.
- **D-021e** Gate pass or fail is decided on the point estimate, and a 95% bootstrap CI is reported.
- Courts "present throughout the period" means courts that appear in both 2025 and 2026.

### D-028: Agreement and analysis rules
- **D-028a** Top-up sets are pooled with the gate set for agreement and enter the analysis as gold (gate set now per D-042).
- **D-028b** A quarter is merged into its half-year when it or its half-year partner has fewer than 20 decisions, so periods never overlap.
- **D-028c** The trend regression's reference court level is fixed to `trial`; dropping the court-level control is flagged.
- **D-028d** The mismatch indicator uses effective maximum B (mentioned-only = none_stated) in agreement, gold and analysis. Raw-B mismatch is secondary.
- **D-028e** For LLM vs gold, the PABAK rarity rule uses gold prevalence.

### D-034: Minority-prevalence rule adopted
Rarity is minority prevalence (D-021a) because a near-universal category such as `fabricated` would otherwise hit the kappa paradox.

### D-045: Full-text input; excluded decisions
The LLM reads the whole decision, as coders do, instead of keyword passages (median 47% of the text; replaces D-018). Decisions with S1 = Yes are dropped before any rate (attrition step `in_scope`): for gold only if both coders said Yes, for LLM rows by the LLM's answer. In the agreement gate they count as A = No, B = none.

### D-046: Second human gate failure; gold by discussion
Validation30 blind agreement (n = 30) failed: Variable B 3-level kappa 0.507, fabricated 0.603 (misrepresented 0.733, false_quote 0.800 passed). Disagreements ran mostly one way; one coder had received rule clarifications during coding and the other had not, which is reported. Under D-011b no category was dropped (B is the core of the study). The two coders resolved disagreements jointly after both blind submissions, clarifying the shared rulebook on the same 30 decisions. Decision 1389, excluded by both, was ruled in scope.

### D-049: Gold Variable A is the coders' agreed reading
Overrule-rule gold A was Charlotin-anchored by construction. Against the coders' blind text-only A, Charlotin scored kappa 0.56 / 0.46 / 0.54 (fabricated / misrepresented / false quote) and the LLM 0.78 / 0.92 / 0.70: Charlotin measures a looser construct than "what this court found". Gold A became the coders' agreed text reading (D-011a discussion mode, by decision). The D-047 re-gate run, re-scored against this gold with no new calls, passed: B 0.750, fabricated 0.769, misrepresented 0.865, false quote 0.733, coverage 30/30. LLM rows take both A and B from the LLM.

## LLM labelling and gate

### D-005: Model and budget
Claude Sonnet 5.5 via the Anthropic API (Haiku 5.5 allowed for comparison); $30 cap, full run about $8.

### D-009: Model ID and sampling settings
`claude-sonnet-5-5` is the complete ID (no dated version). The model rejects the pre-registered temperature 0, so temperature is omitted, output is JSON-schema constrained and thinking is off. Reproducibility rests on the pinned model, hashed prompt and rulebook, and a log of every call.

### D-018: Passage input
Superseded by D-045 (full text); the Batch API for the full run still holds.

### D-024: LLM defaults
- **D-024a** Error keywords were added to passage extraction; passages now only highlight text in the coding app (D-045).
- **D-024b** Effort `high` (API default); the comparison with `low` was dropped (D-038).
- **D-024e** Labels with unresolved evidence stay in the gate; unresolved Variable A evidence or invalid output goes to flagged review (D-050).
- Every gate decision needs a valid LLM label (coverage 1.0).

### D-025: Logged API calls
Every API call is logged and identical requests are replayed, not resent; a budget guard gates paid calls.

### D-030: LLM gate and evidence check
- **D-030a** The LLM gate set is that of D-042; only a passed gate unlocks the full run.
- **D-030b** Other models need an explicit, logged override.
- **D-030c** Unfound Variable A evidence → flagged review; unfound Variable B evidence → label kept, flagged, and excluded in a robustness check.
- **D-030d** Quotes under 4 tokens or with an ellipsis fail and are re-queued (refined by D-033a).
- **D-030f** LLM labels and the flagged list are kept out of coders' view, with generic reasons.

### D-033a: Ellipses written by the court
A quote containing "..." passes only if the whole quote, dots included, appears contiguously in the text.

### D-047: First LLM gate failed; rulebook revised once; re-gate on the same 30
The first LLM gate failed: B 3-level kappa 0.647, misrepresented 0.667, false_quote 0.591 (fabricated 0.772 passed; coverage 30/30). Causes: one degenerate output that passed schema validation, the model being stricter than coders where the rulebook was silent, and B rule slips. Instead of D-011d, the rulebook was fixed once and the model re-gated on the same 30 decisions with the same thresholds. A pass therefore shows rule-following on the decisions the rules were tuned on, not generalisation. A 20-decision top-up was drawn and dropped before coding.

### D-048: Variable A from Charlotin
Superseded by D-049. (The re-gate failed only misrepresented, 0.667, mostly where gold followed Charlotin; Charlotin-sourced A was briefly adopted.)

### D-050: Full run; flagged review narrowed
495 decisions labelled (0 invalid after retry); evidence 1,153 exact, 20 fuzzy, 7 unresolved labels in 6 decisions. Flagging for LLM-vs-Charlotin A differences (196 decisions) was turned off, since under D-049 these no longer signal LLM error. Flagged review covers only unresolved A evidence or invalid output (4 decisions), coded blind by both coders as gold.

### D-051: Pilot20 labelled by the LLM
The 20 calibration-only pilot decisions enter the analysis with LLM labels; the 3 practice decisions are excluded.

### D-052: Flagged-review gold
Both coders agreed perfectly on the 4 flagged decisions; their A and B are used (as in D-049).

## Analysis

### D-053: Final analysis set and results
Only readable texts enter the analysis, removing two LLM-labelled likely non-English decisions (572, 1783). Final: 529 in-scope decisions (gold 29, flagged-review gold 4, LLM 496); 268 state a duty. The main mismatch rate is 79/268 = 29.5% (95% Wilson CI 24.3–35.2%). Restricted to duty-stating decisions with a misrepresentation or false quote: 79/198 = 39.9% (33.3–46.8%). No time trend (OR per quarter 1.005, p = 0.94). Robustness checks exclude mixed-party rows (D-014), derivative decisions (D-036), unresolved-B decisions (D-030c) and Charlotin `Alleged` = Yes rows (an added check, D-031f). A stretch check counts `none_stated` decisions as mismatches.

## Deviations from the pre-registered plan

- Temperature 0 replaced by schema-constrained output and call logging (D-009).
- Hand-coding cut from 70 to 50 decisions; gate and gold on validation30 only (D-038, D-042).
- Pilot failed agreement (D-039); instrument simplified, B gate on a 3-level scale (D-041).
- Human gate failed again on validation30; gold settled by discussion and rulebook clarified on the same 30 decisions (D-046).
- First LLM gate failed; instead of D-011d's 100–150 hand-coded decisions, the rulebook was revised once and re-gated on the same 30, so the pass does not show generalisation (D-047).
- Gold Variable A changed from the overrule rule (D-010) to the coders' agreed reading (D-049; interim D-048).
- LLM reads full text, not passages (D-045); pre-gate LLM pilot dropped (D-038).
- Flagged review narrowed to unresolved A evidence and invalid outputs (D-050).
- Non-English decisions dropped (D-026, D-029c, D-053); out-of-scope decisions dropped (D-045).
- Added robustness checks: derivative decisions (D-036) and Charlotin `Alleged` rows (D-031f).
