#!/usr/bin/env python
"""Step 11: verify every LLM supporting sentence against the decision text (spec 7.3).

Usage:
    .venv/bin/python scripts/11_check_evidence.py --run <run_id>                    # check only
    .venv/bin/python scripts/11_check_evidence.py --run <run_id> --approve-cost 0.50  # + paid re-queue
    .venv/bin/python scripts/11_check_evidence.py --run <run_id> --mock               # mock re-queue
    .venv/bin/python scripts/11_check_evidence.py --run <run_id> --skip-requeue       # mark unresolved, no calls

For each label: a quote containing an ellipsis fails (``ellipsis``), a quote under
llm.evidence_min_tokens words fails (``too_short``) (D-030d); otherwise exact match after
normalisation, else fuzzy (token-level similarity >= llm.evidence_fuzzy_threshold, default
0.95), else ``not_found``. The thresholds recorded in the run's run.json are used. A
decision with a failed quote is re-queued ONCE (the whole decision is re-labelled with a
corrective instruction listing the failed quotes and why). Quotes that still fail are
marked ``unresolved`` and counted. Quotes are never rewritten.

--mock is accepted only for mock runs and real re-queue calls only for real runs. A model
outside llm.allowed_models needs --allow-model <id> again for the re-queue (logged).

Without --approve-cost / --mock / --skip-requeue, the script stops after checking if any
re-queue is needed (writes requeue_pending.csv with an estimate) and does not write final.jsonl.

Outputs in llm_runs/<run_id>/: final.jsonl (one LLMLabelOutput per decision, with
evidence_check per label path), evidence_report.json / .md.
Exit codes: 0 done, 4 re-queue pending (approval needed), 2 refused, 3 budget stop,
5 stopped by API errors, 1 other error.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mismatch import llm_label as L  # noqa: E402
from mismatch.config import PROJECT_ROOT, load_config, write_run_record  # noqa: E402
from mismatch.llm_client import (BudgetExceeded, CostNotApproved, FatalAPIError, LLMClient, LLMError,  # noqa: E402
                                 MockClient, TooManyAPIErrors, make_client)


def main(argv: Sequence[str] | None = None, *, cfg: Mapping[str, Any] | None = None, root: Path | None = None,
         client: LLMClient | None = None, echo: Callable[[str], None] = print) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--approve-cost", type=float)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--skip-requeue", action="store_true")
    ap.add_argument("--allow-model", help="allow this one model outside llm.allowed_models for the re-queue (logged)")
    args = ap.parse_args(argv)
    cfg = cfg or load_config()
    paths = L.Paths(Path(root) if root else PROJECT_ROOT, cfg)
    try:
        run = L.Run.open(paths, args.run)
        if client is None and (args.mock or args.approve_cost is not None):
            if run.meta.get("mock") and not args.mock:
                raise L.GuardError("This is a mock run; re-queue it with --mock, not with real calls.")
            client = make_client(cfg, mock=args.mock,
                                 mock_client=MockClient(default=L.mock_label_from_request) if args.mock else None)
        if client is not None and not client.is_mock and args.approve_cost is None:
            raise CostNotApproved("Real re-queue calls need --approve-cost <USD>.")
        res = L.run_evidence_check(cfg, paths, args.run, client, approve_cost=args.approve_cost,
                                   skip_requeue=args.skip_requeue, allow_model=args.allow_model, echo=echo)
    except (L.GuardError, CostNotApproved) as exc:
        echo(f"REFUSED: {exc}")
        return 2
    except BudgetExceeded as exc:
        echo(f"STOPPED (budget): {exc}")
        return 3
    except (FatalAPIError, TooManyAPIErrors) as exc:
        echo(f"STOPPED (API errors): {exc}")
        return 5
    except LLMError as exc:
        echo(f"ERROR: {exc}")
        return 1
    rep = res.report
    for k, v in rep.items():
        if k not in ("at",):
            echo(f"  {k}: {v}")
    if res.pending_requeue:
        return 4
    write_run_record("scripts/11_check_evidence.py", inputs=[str(paths.run_dir(args.run) / "outputs.jsonl")],
                     outputs=[str(paths.run_dir(args.run) / "final.jsonl")],
                     counts={k: v for k, v in rep.items() if isinstance(v, (int, float))},
                     extra={"run_id": args.run, "stopped": res.stopped},
                     log_path=paths.root / "results" / "run_log.jsonl")
    if res.stopped:
        return 3
    echo(f"Wrote {paths.run_dir(args.run) / 'final.jsonl'}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
