# Override summary: `flagged_review`

Decisions: n = 4; decision-category pairs: n = 12.
Rule (instructor comment I-3, spec section 4): final = Charlotin's value unless BOTH coders reject it.

| category | pairs | both accept | one reject (retained) | both reject (overruled) | flipped true->false | flipped false->true |
|---|---|---|---|---|---|---|
| fabricated | 4 | 4 | 0 | 0 | 0 | 0 |
| misrepresented | 4 | 3 | 0 | 1 | 1 | 0 |
| false_quote | 4 | 4 | 0 | 0 | 0 | 0 |

Overall: both accept 11, one reject 0, both reject 1 of 12 pairs. Overrule rate 8.3% (trigger > 20%: not exceeded).

D-011a: if more than 20% of decision-category pairs in the validation set are overruled, Charlotin labels are deemed unreliable and the fallback applies (both coders code Variable A, disagreements resolved by discussion). Reported here, not enforced: the fallback is a separate mode, scripts/09 --a-by-discussion, allowed only when the trigger is exceeded.

Gold core Variable A source: discussion (D-011a fallback).
Gold core Variable A differs from the overrule rule in 0 decision-category pair(s). The override log above still shows the overrule rule's values.

Notes tags (D-036; either coder): `[derivative_decision]` n = 0, `[duty_implied_only]` n = 1 of 4 decisions.
