#!/usr/bin/env python
"""Step 10: label decisions with the LLM using the rulebook (spec 7.2, 7.5; D-044).

Usage (one command per step):
    # 1. Estimate the cost first (offline, no API call). Show it to the user.
    .venv/bin/python scripts/10_llm_label.py --set validation30 --estimate-cost
    #    after the gate-set runs, re-project from their measured token counts:
    .venv/bin/python scripts/10_llm_label.py --set full --estimate-cost --from-run <validation30_run_id>

    # 2. Dry run with fake responses (free; outputs are marked MOCK):
    .venv/bin/python scripts/10_llm_label.py --set practice --mock

    # 3. Real runs on the gate set (D-042: validation30 + top-ups), only after the user
    #    approved the estimate and both coders' validation30 submissions exist:
    .venv/bin/python scripts/10_llm_label.py --set validation30 --approve-cost 1.00
    .venv/bin/python scripts/10_llm_label.py --set full --batch --approve-cost 10.00   # needs the scripts/12 gate PASS

Options:
    --set NAME           practice | pilot20 | validation30 | validation_topup<k> | full
    --limit N            label only the first N decisions (sample order)
    --model ID           override llm.model (must have a price in config and be in
                         llm.allowed_models: Sonnet 5.5 or Haiku 5.5, D-030b)
    --allow-model ID     allow one model outside llm.allowed_models (logged in events.jsonl)
    --batch              use the Message Batches API (50% cheaper; results within 24 h)
    --run-id ID          resume an existing run (decisions already labelled are skipped and
                         no logged call is ever re-sent)
    --approve-cost USD   required for real calls; the run stops before exceeding it or the
                         project budget (llm.approved_budget_usd) recorded in results/llm_spend.csv
    --override-gate "reason"   full run without a PASS gate; the reason is logged
    --mock               use MockClient (no network, no cost)

Guards (D-042: gate and gold on validation30 (+ top-ups); pilot20 is calibration only):
validation30 and every validation_topup<k> are refused until
coding/submissions/<coder>_<set>.jsonl exists for every coder in project.coders, matches its
.sha256 file and has a Step-1 record for every sample decision of that set. pilot20 and
practice are ordinary, unguarded sets. validation50 is never labelled as a set (it is not
coded and contains validation30). A full run is refused unless
results/llm_vs_gold/gate_latest.json says PASS on the gate set (llm.gate_set = validation30:
validation30 + every top-up) for the same model, prompt, rulebook and request settings (or
--override-gate is given). Cost figures are ESTIMATES (character-based token counts);
the worst-case figure the budget guard uses is an estimate too, not a hard upper bound.

Outputs: llm_runs/<run_id>/{run.json, frozen/, calls.jsonl, outputs.jsonl, cost_summary.jsonl,
events.jsonl}; one row per paid call in results/llm_spend.csv; results/cost/estimate_*.md.
Exit codes: 0 ok, 2 refused by a guard or missing approval, 3 stopped by the budget,
5 stopped by API errors (authentication/permission/billing, or too many errors in a row),
1 other error.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mismatch import llm_label as L  # noqa: E402
from mismatch.config import PROJECT_ROOT, load_config, write_run_record  # noqa: E402
from mismatch.llm_client import (BudgetExceeded, CostNotApproved, FatalAPIError, LLMClient, LLMError,  # noqa: E402
                                 MockClient, TooManyAPIErrors, make_client)


def _set_name(v: str) -> str:
    if L.labelable_set(v):
        return v
    raise argparse.ArgumentTypeError(f"--set must be practice, pilot20, validation30, validation_topup<k> or full "
                                     f"(got {v!r}; validation50 is not coded, D-042)")


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, type=_set_name)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--model")
    ap.add_argument("--allow-model", help="allow this one model outside llm.allowed_models (logged)")
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--run-id")
    ap.add_argument("--estimate-cost", action="store_true")
    ap.add_argument("--from-run", help="with --estimate-cost: use measured token counts of this real run")
    ap.add_argument("--approve-cost", type=float)
    ap.add_argument("--override-gate")
    ap.add_argument("--mock", action="store_true")
    return ap.parse_args(argv)


def run_estimate(cfg: Mapping[str, Any], paths: L.Paths, args: argparse.Namespace, client: LLMClient | None,
                 echo: Callable[[str], None]) -> int:
    """Offline estimate only: no API call of any kind (the count_tokens endpoint is not used)."""
    sets = L.default_estimate_sets(paths)
    if args.set not in sets:
        sets.insert(0, args.set)
    est = L.estimate_costs(cfg, paths, model=args.model, sets=sets, from_run=args.from_run)
    text = L.format_estimate(est)
    echo(text)
    paths.cost_dir.mkdir(parents=True, exist_ok=True)
    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (paths.cost_dir / f"estimate_{ts}.md").write_text(text)
    (paths.cost_dir / f"estimate_{ts}.json").write_text(json.dumps(est, indent=2, default=str) + "\n")
    echo(f"Written: {paths.cost_dir / f'estimate_{ts}.md'}")
    return 0


def main(argv: Sequence[str] | None = None, *, cfg: Mapping[str, Any] | None = None, root: Path | None = None,
         client: LLMClient | None = None, echo: Callable[[str], None] = print,
         sleep: Callable[[float], None] | None = None) -> int:
    args = parse_args(argv)
    cfg = cfg or load_config()
    paths = L.Paths(Path(root) if root else PROJECT_ROOT, cfg)
    try:
        if args.estimate_cost:
            return run_estimate(cfg, paths, args, client, echo)
        if client is None:
            client = make_client(cfg, mock=args.mock,
                                 mock_client=MockClient(default=L.mock_label_from_request) if args.mock else None)
        if not client.is_mock and args.approve_cost is None:
            raise CostNotApproved("Real API calls need --approve-cost <USD>. Run with --estimate-cost first and get "
                                  "the user's approval of the estimate. (Use --mock for a free dry run.)")
        res = L.run_labelling(cfg, paths, args.set, client, run_id=args.run_id, model=args.model, limit=args.limit,
                              batch=args.batch, approve_cost=args.approve_cost, override_gate=args.override_gate,
                              allow_model=args.allow_model, echo=echo, sleep=sleep)
    except (L.GuardError, CostNotApproved) as exc:
        echo(f"REFUSED: {exc}")
        return 2
    except BudgetExceeded as exc:
        echo(f"STOPPED (budget): {exc}")
        return 3
    except (FatalAPIError, TooManyAPIErrors) as exc:
        echo(f"STOPPED (API errors): {exc} Every paid call so far is in the ledger; re-run the same command "
             f"with --run-id to resume.")
        return 5
    except LLMError as exc:
        echo(f"ERROR: {exc}")
        return 1
    n_ok = sum(1 for o in res.outputs if o["status"] == "ok")
    n_bad = len(res.outputs) - n_ok
    st = res.stats
    echo(f"Done: {n_ok} valid, {n_bad} invalid after retry, {res.n_skipped_done} skipped (already labelled), "
         f"{res.n_unavailable} without text. New calls {st.calls}, reused from log {st.reused}, "
         f"tokens {st.usage.as_dict()}, estimated cost ${st.cost_usd:.4f}.")
    echo(f"Run directory: {res.run.dir}. Next: scripts/11_check_evidence.py --run {res.run.run_id}")
    write_run_record(
        "scripts/10_llm_label.py", inputs=[str(paths.rulebook)] if paths.rulebook.exists() else [],
        outputs=[str(res.run.outputs_path)],
        counts={"target": res.n_target, "valid": n_ok, "invalid": n_bad, "skipped_done": res.n_skipped_done,
                "unavailable": res.n_unavailable, "calls": st.calls, "reused": st.reused,
                "cost_usd": round(st.cost_usd, 6)},
        extra={"run_id": res.run.run_id, "set": args.set, "mock": client.is_mock, "stopped": res.stopped,
               "gate": res.run.meta.get("gate")},
        log_path=paths.root / "results" / "run_log.jsonl")
    return 3 if res.stopped else 0


if __name__ == "__main__":
    sys.exit(main())
