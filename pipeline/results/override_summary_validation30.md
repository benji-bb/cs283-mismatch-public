# Override summary: `validation30`

Decisions: n = 30; decision-category pairs: n = 90.
Rule (instructor comment I-3, spec section 4): final = Charlotin's value unless BOTH coders reject it.

| category | pairs | both accept | one reject (retained) | both reject (overruled) | flipped true->false | flipped false->true |
|---|---|---|---|---|---|---|
| fabricated | 30 | 25 | 2 | 3 | 1 | 2 |
| misrepresented | 30 | 24 | 3 | 3 | 0 | 3 |
| false_quote | 30 | 25 | 1 | 4 | 0 | 4 |

Overall: both accept 74, one reject 6, both reject 10 of 90 pairs. Overrule rate 11.1% (trigger > 20%: not exceeded).

D-011a: if more than 20% of decision-category pairs in the validation set are overruled, Charlotin labels are deemed unreliable and the fallback applies (both coders code Variable A, disagreements resolved by discussion). Reported here, not enforced: the fallback is a separate mode, scripts/09 --a-by-discussion, allowed only when the trigger is exceeded.

Gold core Variable A source: discussion (D-011a fallback).
Gold core Variable A differs from the overrule rule in 6 decision-category pair(s). The override log above still shows the overrule rule's values.

Notes tags (D-036; either coder): `[derivative_decision]` n = 0, `[duty_implied_only]` n = 8 of 30 decisions.
