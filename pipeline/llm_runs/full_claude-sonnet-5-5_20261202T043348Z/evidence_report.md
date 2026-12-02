# Evidence check: run `full_claude-sonnet-5-5_20261202T043348Z`

Normaliser: mismatch.text_extract.normalise

| quantity | value |
|---|---|
| n_decisions_labelled | 495 |
| n_invalid_outputs | 0 |
| n_no_text | 0 |
| initial_label_methods | {'exact': 1130, 'fuzzy': 22, 'not_found': 30, 'ellipsis': 0, 'too_short': 1, 'unresolved': 0} |
| n_decisions_requeued | 27 |
| n_requeue_invalid | 0 |
| pending_requeue | [] |
| skipped_requeue | [] |
| final_label_methods | {'exact': 1153, 'fuzzy': 20, 'not_found': 0, 'ellipsis': 0, 'too_short': 0, 'unresolved': 7} |
| final_unresolved_reasons | {'exact': 0, 'fuzzy': 0, 'not_found': 7, 'ellipsis': 0, 'too_short': 0, 'unresolved': 0} |
| n_unresolved_labels | 7 |
| n_decisions_with_unresolved | 6 |
| n_fuzzy_labels | 20 |

`fuzzy` matches are listed with score and matched text in final.jsonl (evidence_detail) for audit. Quotes are never rewritten. A quote fails as `not_found`, `ellipsis` (any '...' or ellipsis character, D-030d) or `too_short` (fewer than the configured minimum of words); failures left after the single re-queue are `unresolved`.
