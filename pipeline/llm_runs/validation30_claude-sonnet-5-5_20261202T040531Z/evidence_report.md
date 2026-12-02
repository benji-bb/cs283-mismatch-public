# Evidence check: run `validation30_claude-sonnet-5-5_20261202T040531Z`

Normaliser: mismatch.text_extract.normalise

| quantity | value |
|---|---|
| n_decisions_labelled | 30 |
| n_invalid_outputs | 0 |
| n_no_text | 0 |
| initial_label_methods | {'exact': 64, 'fuzzy': 0, 'not_found': 2, 'ellipsis': 0, 'too_short': 0, 'unresolved': 0} |
| n_decisions_requeued | 2 |
| n_requeue_invalid | 0 |
| pending_requeue | [] |
| skipped_requeue | [] |
| final_label_methods | {'exact': 66, 'fuzzy': 0, 'not_found': 0, 'ellipsis': 0, 'too_short': 0, 'unresolved': 0} |
| final_unresolved_reasons | {'exact': 0, 'fuzzy': 0, 'not_found': 0, 'ellipsis': 0, 'too_short': 0, 'unresolved': 0} |
| n_unresolved_labels | 0 |
| n_decisions_with_unresolved | 0 |
| n_fuzzy_labels | 0 |

`fuzzy` matches are listed with score and matched text in final.jsonl (evidence_detail) for audit. Quotes are never rewritten. A quote fails as `not_found`, `ellipsis` (any '...' or ellipsis character, D-030d) or `too_short` (fewer than the configured minimum of words); failures left after the single re-queue are `unresolved`.
