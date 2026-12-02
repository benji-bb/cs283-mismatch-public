"""Local hand-coding app for the two human coders (spec section 5).

Launch (from the project root):

    make code CODER=aj SET=practice
    # or, equivalently:
    .venv/bin/streamlit run app/coding_app.py --server.address 127.0.0.1 \
        --browser.gatherUsageStats false -- --coder aj --set practice

Options after ``--``: ``--coder`` (aj | benji), ``--set`` (practice | pilot20 |
validation30 | flagged_review | validation_topup<k>; validation50 is retired as a coding set, D-038), ``--data-root`` (default: ``app.data_root`` in
config). Environment variables ``MISMATCH_CODER``, ``MISMATCH_SET``,
``MISMATCH_DATA_ROOT`` and ``MISMATCH_CONFIG`` do the same (used by tests).

Blinding: every file read goes through ``BlindingGuard`` (src/mismatch/coding_store.py).
Charlotin's labels are loaded only after Step 1 is saved and the coder presses
Reveal, which locks Step 1. The app never reads the other coder's files or llm_runs/.
"""
from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "app"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import coding_helpers as H  # noqa: E402
from mismatch.coding_store import (  # noqa: E402
    AppPaths,
    BlindingViolation,
    CodingStore,
    StoreError,
    normalize_step1,
    validate_coder_id,
    validate_set,
)
from mismatch.config import load_config  # noqa: E402
from mismatch.schemas import (  # noqa: E402
    CHARLOTIN_JUDGMENTS,
    CONFIDENCE_LEVELS,
    CORE_CATEGORIES,
    DUTY_SOURCES,
    FORM_FULL,
    FORM_SIMPLE,
    EXPLICITNESS,
    IMPOSED_OR_MENTIONED,
    SANCTION_TYPES,
    VARIABLE_A_OPTIONS,
    VARIABLE_B_LEVELS,
    max_b_level,
    validate_step1,
    validate_step2,
)

APP_VERSION = "0.1.0"

LABELS: dict[str, str] = {
    "fabricated": "Fabricated authority (does not exist)",
    "misrepresented": "Misrepresented holding (real authority, wrong proposition)",
    "false_quote": "False quotation (quoted words not in source)",
    "other": "Other error (describe)",
    "cannot_determine": "Cannot determine (errors not described specifically)",
    "none_stated": "None stated",
    "existence": "Existence (the authority exists)",
    "citation": "Citation (reporter, volume, page, pin cite correct)",
    "support": "Support (read it; it supports the proposition)",
    "quotation": "Quotation (quotes match word for word)",
    "explicit": "Explicit",
    "inferred": "Inferred",
    "imposed": "Imposed on this lawyer",
    "mentioned": "Only mentioned",
    "quoted_rule": "Quoted rule (Rule 11, local rule, standing order, conduct rule)",
    "judge_words": "Judge's own words",
    "none": "None",
    "warning_admonishment": "Warning / admonishment",
    "monetary": "Monetary sanction",
    "fee_award": "Fee award",
    "referral_to_bar": "Referral to bar",
    "striking_filing": "Striking filing",
    "dismissal": "Dismissal",
    "low": "Low", "medium": "Medium", "high": "High",
    "accept": "Accept", "reject": "Reject",
    "yes": "Yes", "no": "No",
}
#: Sanction options share some codes with other fields ("other", "none"); give them their own labels.
SANCTION_LABELS: dict[str, str] = {**{k: LABELS.get(k, k) for k in SANCTION_TYPES},
                                   "none": "None", "other": "Other sanction (say which in Notes)"}
HELP = {
    "explicit": ("Explicit: the court names the check or its substance. Inferred: you infer it "
                 "from general language such as 'verify the accuracy of citations'."),
    "imposed": ("Imposed: the court holds THIS lawyer to the duty ('counsel was required to / "
                "failed to'). Mentioned: the court only quotes or describes a standard in passing."),
    "checks": ("Tick every check the court said the lawyer should have performed. "
               "Use 'None stated' alone if the court prescribes no check."),
    "a_cats": ("What the COURT found, not what you suspect. Paste a supporting sentence for each. "
               "If the court found no AI error, choose 'Cannot determine' and write "
               "[no_error_found] in Notes (old pilot rules, A9)."),
    "notes": ("Free text. Start with any tags that apply: [generic_verify], [bare_rule], "
              "[no_error_found], [derivative_decision], [duty_implied_only] (old pilot rules, section 4)."),
}
STATUS_TEXT = {
    "done": "[done]", "step2_pending": "[step 2 pending]", "step1_saved": "[step 1 saved]",
    "skipped": "[skipped]", "draft": "[draft]", "not_started": "[ ]",
}


def lab(x: Any) -> str:
    return LABELS.get(str(x), str(x))


def lab_sanction(x: Any) -> str:
    return SANCTION_LABELS.get(str(x), str(x))


def bullets(problems: list[str]) -> str:
    """Validator messages as on-screen bullet text (friendly names first)."""
    return "\n- " + "\n- ".join(H.friendly_problems(problems))


# ---------------------------------------------------------------------------
# Launch arguments and session context
# ---------------------------------------------------------------------------


def parse_launch_args(argv: list[str] | None = None) -> dict[str, str | None]:
    """Read --coder/--set/--data-root from argv, falling back to environment variables."""
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--coder")
    ap.add_argument("--set", dest="set_name")
    ap.add_argument("--data-root")
    ns, _ = ap.parse_known_args(sys.argv[1:] if argv is None else argv)
    return {
        "coder": ns.coder or os.environ.get("MISMATCH_CODER"),
        "set": ns.set_name or os.environ.get("MISMATCH_SET"),
        "data_root": ns.data_root or os.environ.get("MISMATCH_DATA_ROOT"),
    }


def get_cfg() -> dict[str, Any]:
    return load_config(os.environ.get("MISMATCH_CONFIG") or None)


class Ctx:
    """Per-run handles rebuilt from the fixed session identity."""

    def __init__(self) -> None:
        ss = st.session_state
        self.cfg = get_cfg()
        self.coders = list(self.cfg["project"]["coders"])
        self.paths = AppPaths.from_config(self.cfg, ss["data_root"])
        self.store = CodingStore(
            self.paths, ss["coder_id"], ss["set_name"], self.coders,
            app_version=APP_VERSION,
            codebook_version=str((self.cfg.get("app") or {}).get("codebook_version", "v0")),
        )
        self.data = H.DataSource(self.paths, self.store.guard)
        self.order: list[str] = ss["order"]
        self.form = coding_form(self.cfg)

    @property
    def did(self) -> str:
        return self.order[st.session_state["idx"]]


def coding_form(cfg: dict[str, Any]) -> str:
    """Form for new Step-1 answers: ``app.form`` in config, or ``MISMATCH_FORM`` (tests)."""
    form = os.environ.get("MISMATCH_FORM") or str((cfg.get("app") or {}).get("form", FORM_FULL))
    return form if form in (FORM_FULL, FORM_SIMPLE) else FORM_FULL


def step1_payload(ss: Any) -> dict[str, Any]:
    """Step-1 payload from whichever form is on screen for this decision."""
    if ss.get("_form") == FORM_SIMPLE:
        return H.simple_form_to_step1(ss)
    return H.form_to_step1(ss)


def flash(kind: str, msg: str) -> None:
    st.session_state.setdefault("_flash", []).append((kind, msg))


def elapsed() -> float:
    return time.time() - float(st.session_state.get("_timer_start", time.time()))


def reset_timer() -> None:
    st.session_state["_timer_start"] = time.time()


# ---------------------------------------------------------------------------
# Loading a decision into the widgets
# ---------------------------------------------------------------------------


def step2_form(ctx: Ctx, did: str) -> dict[str, Any]:
    ss = st.session_state
    return {c: {"judgment": ss.get(H.c_judgment_key(c)), "rationale": ss.get(H.c_rationale_key(c)) or ""}
            for c in CORE_CATEGORIES}


def snapshot(ctx: Ctx) -> None:
    """Record the current form as the saved baseline for both steps."""
    snapshot1()
    snapshot2(ctx)


def snapshot1() -> None:
    ss = st.session_state
    ss["_snap1"] = normalize_step1(step1_payload(ss))


def snapshot2(ctx: Ctx) -> None:
    st.session_state["_snap2"] = step2_form(ctx, ctx.did)


def dirty1() -> bool:
    ss = st.session_state
    return normalize_step1(step1_payload(ss)) != ss.get("_snap1")


def dirty2(ctx: Ctx) -> bool:
    return step2_form(ctx, ctx.did) != st.session_state.get("_snap2")


def load_decision(ctx: Ctx, idx: int) -> None:
    """Put decision ``idx`` on screen with the coder's own latest saved answers."""
    ss = st.session_state
    idx = max(0, min(idx, len(ctx.order) - 1))
    ss["idx"] = idx
    ss["jump"] = idx
    did = ctx.order[idx]
    stt = ctx.store.state(did)
    saved = ctx.store.current_step1(did)
    # A decision saved with the full form keeps the full form (so old records can still be
    # viewed and amended); everything else uses the configured form (D-042).
    ss["_form"] = FORM_FULL if (saved and not H.is_simple(saved)) else ctx.form
    if saved and H.is_simple(saved):
        ss["_form"] = FORM_SIMPLE
    # Both forms share the Variable A evidence keys: blank the inactive form first, then
    # load the active one, so its saved sentences are what ends up on screen.
    if ss["_form"] == FORM_SIMPLE:
        loaders = ((H.step1_to_form, None), (H.step1_to_simple_form, saved))
    else:
        loaders = ((H.step1_to_simple_form, None), (H.step1_to_form, saved))
    for fn, src in loaders:
        for k, v in fn(src).items():
            ss[k] = v
    judg = (stt.reveal or {}).get("charlotin") or {}
    for c in CORE_CATEGORIES:
        ss[H.c_judgment_key(c)] = (judg.get(c) or {}).get("judgment")
        ss[H.c_rationale_key(c)] = (judg.get(c) or {}).get("rationale", "")
    ss["amend_mode"] = False
    ss["amend_reason"] = ""
    ss["find_terms"] = ss.get("find_terms", "")
    reset_timer()
    snapshot(ctx)


# ---------------------------------------------------------------------------
# Callbacks (run before the script body, so they may set widget values)
# ---------------------------------------------------------------------------


def _autosave(ctx: Ctx, skipped: bool = False, leaving: bool = True) -> None:
    """Save unsaved work on the current decision (before leaving it, or before export).

    ``leaving`` is True when the caller is about to load another decision (Prev,
    Next, Skip, Go to). Only then are unsaved amend-mode edits really discarded, so
    only then does the "discarded" warning appear. With ``leaving=False`` (Export)
    the edits stay on screen and the coder is told they are not saved yet.

    Skip marks only an *incomplete* Step 1 as skipped. On a decision whose Step 1
    is complete (or locked) Skip behaves like Next: unsaved changes are autosaved
    and nothing is marked skipped (the store enforces this too).
    """
    did = ctx.did
    stt = ctx.store.state(did)
    ss = st.session_state
    try:
        if not stt.locked:
            if dirty1() or (skipped and not stt.blind_complete):
                rec = ctx.store.save_blind(did, step1_payload(ss), elapsed(), skipped=skipped)
                if not leaving:
                    snapshot1()
                kind = "complete" if rec["complete"] else ("draft, skipped" if rec.get("skipped") else "draft")
                flash("info", f"Autosaved Step 1 for {did} ({kind}).")
                if skipped and rec["complete"]:
                    flash("info", f"Decision {did} has a complete Step 1, so it was not marked skipped.")
            elif skipped:
                flash("info", f"Decision {did} already has a complete Step 1, so it was not marked "
                              "skipped (Skip only marks unfinished Step 1 drafts).")
        else:
            if ss.get("amend_mode") and dirty1():
                if leaving:
                    flash("warning", f"Unsaved amendment for {did} was discarded (amendments need "
                                     "'Save amendment' and a reason).")
                else:
                    flash("warning", f"Your Step 1 amendment for {did} is NOT saved and is not in this "
                                     "export. Write a reason and press 'Save amendment', then export again.")
            if dirty2(ctx):
                rec = ctx.store.save_reveal(did, _charlotin_payload(ctx, did), elapsed())
                if not leaving:
                    snapshot2(ctx)
                flash("info", f"Autosaved Step 2 for {did} ({'complete' if rec['complete'] else 'draft'}).")
            if skipped:
                flash("info", f"Step 1 for {did} is locked, so Skip only moved on (nothing marked skipped).")
    except (StoreError, BlindingViolation, H.MissingInput) as e:
        flash("error", str(e))


def cb_nav(delta: int = 0, skipped: bool = False) -> None:
    ctx = Ctx()
    _autosave(ctx, skipped=skipped)
    load_decision(ctx, (st.session_state["idx"] + delta) % len(ctx.order))


def cb_jump() -> None:
    ctx = Ctx()
    target = H.jump_target(st.session_state.get("jump"), len(ctx.order))
    if target is None:
        flash("warning", "Could not read the decision you picked; please choose it again.")
        st.session_state["jump"] = st.session_state["idx"]
        return
    _autosave(ctx)
    load_decision(ctx, target)


def cb_save_step1() -> None:
    ctx = Ctx()
    ss = st.session_state
    did = ctx.did
    try:
        rec = ctx.store.save_blind(did, step1_payload(ss), elapsed())
    except StoreError as e:
        flash("error", str(e))
        return
    reset_timer()
    snapshot(ctx)
    if rec["complete"]:
        flash("success", f"Step 1 saved for decision {did}. You can now reveal Charlotin's labels.")
    else:
        flash("error", "Saved as a DRAFT; Step 1 is not complete yet:" + bullets(validate_step1(rec)))


def cb_reveal() -> None:
    ctx = Ctx()
    did = ctx.did
    if dirty1():
        flash("error", "You have unsaved Step 1 changes. Press 'Save Step 1' first.")
        return
    try:
        ctx.store.mark_revealed(did, elapsed())
    except StoreError as e:
        flash("error", str(e))
        return
    reset_timer()
    load_decision(ctx, st.session_state["idx"])
    flash("info", "Charlotin's labels revealed. Step 1 is now locked (changes need 'Amend Step 1').")


def _charlotin_payload(ctx: Ctx, did: str) -> dict[str, Any]:
    vals = ctx.data.charlotin(did, ctx.store)["values"]
    form = step2_form(ctx, did)
    return {c: {"charlotin_value": vals[c], **form[c]} for c in CORE_CATEGORIES}


def cb_save_step2() -> None:
    ctx = Ctx()
    did = ctx.did
    try:
        rec = ctx.store.save_reveal(did, _charlotin_payload(ctx, did), elapsed())
    except (StoreError, BlindingViolation, H.MissingInput) as e:
        flash("error", str(e))
        return
    reset_timer()
    # Only Step 2 is now saved. Unsaved amend-mode edits stay "unsaved", so they are
    # still warned about (and discarded) when the coder leaves the decision.
    snapshot2(ctx)
    if rec["complete"]:
        flash("success", f"Step 2 saved. Decision {did} is complete.")
    else:
        flash("error", "Saved as a DRAFT; Step 2 is not complete yet:" + bullets(validate_step2(rec)))
    if st.session_state.get("amend_mode") and dirty1():
        flash("warning", "Your Step 1 amendment is NOT saved yet. Write a reason and press "
                         "'Save amendment', or untick 'Amend Step 1'. Leaving this decision discards it.")


def _reload_keep_step2(ctx: Ctx) -> None:
    """Reload the saved Step 1 but keep unsaved Step 2 answers on screen (still marked unsaved)."""
    ss = st.session_state
    keep = {k: ss.get(k) for c in CORE_CATEGORIES for k in (H.c_judgment_key(c), H.c_rationale_key(c))}
    load_decision(ctx, ss["idx"])
    for k, v in keep.items():
        ss[k] = v


def cb_save_amend() -> None:
    ctx = Ctx()
    ss = st.session_state
    did = ctx.did
    try:
        ctx.store.save_amend(did, step1_payload(ss), ss.get("amend_reason", ""), elapsed())
    except StoreError as e:
        flash("error", str(e))
        return
    _reload_keep_step2(ctx)
    flash("success", f"Amendment saved for {did}. Your original blind Step 1 is kept unchanged.")


def cb_amend_toggle() -> None:
    ctx = Ctx()
    if not st.session_state.get("amend_mode"):
        # Leaving amend mode discards unsaved Step 1 edits: reload the saved answers.
        _reload_keep_step2(ctx)


def cb_export() -> None:
    ctx = Ctx()
    _autosave(ctx, leaving=False)
    res = ctx.store.export(ctx.order, force=bool(st.session_state.get("force_export")))
    if res.ok:
        flash("warning" if res.forced else "success",
              f"{res.message}\nFile: {res.path}\nSHA-256: {res.sha256}")
    else:
        flash("error", res.message)


def cb_open_pdf(path: str) -> None:
    """Open the original PDF in the computer's default viewer (local machine only)."""
    try:
        if platform.system() == "Darwin":
            subprocess.Popen(["open", path])
        elif platform.system() == "Windows":
            os.startfile(path)  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception as e:  # pragma: no cover - depends on the desktop
        flash("error", f"Could not open the PDF automatically ({e}). Use the download button.")


# ---------------------------------------------------------------------------
# Screens
# ---------------------------------------------------------------------------


def launch_screen(cfg: dict[str, Any], args: dict[str, str | None]) -> None:
    """Pick coder and set once; both stay fixed for the session."""
    ss = st.session_state
    coders = list(cfg["project"]["coders"])
    coder, set_name = args.get("coder"), args.get("set")
    paths = AppPaths.from_config(cfg, args.get("data_root"))
    if coder and set_name:
        try:
            validate_coder_id(coder, coders)
            validate_set(set_name)
        except StoreError as e:
            st.error(f"Cannot start: {e}")
            st.stop()
        ss["coder_id"], ss["set_name"] = coder, set_name
        ss["data_root"] = args.get("data_root")
        return
    st.title("Hand-coding app")
    st.write("Choose your coder ID and the set to code. They stay fixed until you close this tab.")
    c = st.selectbox("Coder ID", coders, index=None, key="pick_coder")
    s = st.selectbox("Set", H.list_known_sets(paths.samples_dir), index=None, key="pick_set")
    if st.button("Start", type="primary", key="start", disabled=not (c and s)):
        ss["coder_id"], ss["set_name"] = c, s
        ss["data_root"] = args.get("data_root")
        st.rerun()
    st.stop()


def init_session(cfg: dict[str, Any]) -> Ctx | None:
    ss = st.session_state
    if "order" not in ss:
        paths = AppPaths.from_config(cfg, ss["data_root"])
        try:
            tmp_store = CodingStore(paths, ss["coder_id"], ss["set_name"], cfg["project"]["coders"])
        except (StoreError, BlindingViolation) as e:
            st.error(f"Cannot start: {e}")
            st.stop()
        data = H.DataSource(paths, tmp_store.guard)
        try:
            order = data.sample_order(ss["set_name"])
        except H.MissingInput as e:
            st.error(str(e))
            st.stop()
        if not order:
            st.error(f"The {ss['set_name']} sample is empty.")
            st.stop()
        try:
            ss["meta"] = data.metadata(order)
        except H.MissingInput as e:
            st.error(str(e))
            st.stop()
        ss["order"] = order
        ctx = Ctx()
        load_decision(ctx, ctx.store.resume_index(order))
        return ctx
    return Ctx()


def sidebar(ctx: Ctx, states: dict[str, Any]) -> None:
    ss = st.session_state
    n = len(ctx.order)
    n_done = sum(1 for d in ctx.order if states[d].done)
    with st.sidebar:
        st.markdown(f"**Coder:** `{ss['coder_id']}`  \n**Set:** `{ss['set_name']}`")
        st.progress(n_done / n if n else 0.0, text=f"{n_done} of {n} decisions done")
        counts: dict[str, int] = {}
        for d in ctx.order:
            counts[states[d].status] = counts.get(states[d].status, 0) + 1
        st.caption(" | ".join(f"{STATUS_TEXT[k]} {v}" for k, v in counts.items()))
        n_flag = sum(1 for d in ctx.order if states[d].flagged)
        if n_flag:
            st.caption(f"Flagged for discussion: {n_flag}")
        meta = ss["meta"]

        def fmt(i: int) -> str:
            d = ctx.order[i]
            flag = " (flag)" if states[d].flagged else ""
            return f"{i + 1}. {STATUS_TEXT[states[d].status]} {meta[d].get('case_name', '')[:40]}{flag}"

        st.selectbox("Go to decision", list(range(n)), format_func=fmt, key="jump", on_change=cb_jump)
        c1, c2, c3 = st.columns(3)
        c1.button("Prev", key="nav_prev", on_click=cb_nav, kwargs={"delta": -1},
                  shortcut="Alt+Left", help="Previous decision (Alt+Left). Unsaved work is autosaved.")
        c2.button("Next", key="nav_next", on_click=cb_nav, kwargs={"delta": 1},
                  shortcut="Alt+Right", help="Next decision (Alt+Right). Unsaved work is autosaved.")
        c3.button("Skip", key="nav_skip", on_click=cb_nav, kwargs={"delta": 1, "skipped": True},
                  help="Skip an unfinished decision: saved as a draft marked [skipped]; come back "
                       "later. On a decision whose Step 1 is complete or locked, Skip works like Next.")
        st.divider()
        with st.expander("Export submission", expanded=(n_done == n)):
            st.write(f"{n_done} of {n} finished (Step 1 and Step 2 saved).")
            st.checkbox("Force export although incomplete (this is recorded)", key="force_export")
            st.button("Export", key="export", on_click=cb_export, type="primary" if n_done == n else "secondary")
        st.caption(f"Autosave file: coding/local/{ss['coder_id']}/{ss['set_name']}.jsonl  \n"
                   f"App {APP_VERSION}, codebook {ctx.store.codebook_version}. "
                   "Dark mode: menu (top right) > Settings > Theme.")


def text_pane(ctx: Ctx, did: str) -> str:
    """Render the full text with highlights; return the normalised text for evidence checks."""
    ss = st.session_state
    pdf = ctx.data.pdf_path(did)
    c1, c2, c3 = st.columns([3, 1, 1])
    c1.text_input("Extra highlight terms (comma-separated)", key="find_terms",
                  placeholder="e.g. Westlaw, pin cite, does not exist")
    if pdf is not None:
        c2.button("Open original PDF", key="open_pdf", on_click=cb_open_pdf, args=(str(pdf),),
                  help="Opens the file in your PDF viewer.")
        c3.download_button("Download PDF", data=ctx.data.guard.read_bytes(pdf), file_name=pdf.name,
                           key="dl_pdf")
    else:
        c2.caption("No original PDF file found locally.")
    try:
        text = ctx.data.text(did)
    except H.MissingInput as e:
        st.error(str(e))
        return ""
    psg = ctx.data.passages(did, text)
    if psg.warning:
        st.caption(psg.warning)
    pcfg = ctx.cfg.get("passages") or {}
    kws = list(pcfg.get("keywords") or []) + list(pcfg.get("extra_keywords") or [])
    err_kws = list(pcfg.get("error_keywords") or [])
    terms = [t for t in str(ss.get("find_terms") or "").split(",") if t.strip()]
    hits, kinds = H.find_hits_kinds(text, H.compile_keywords(kws, terms), H.compile_keywords(err_kws))
    height = int((ctx.cfg.get("app") or {}).get("text_pane_height_px", 720))
    st.html(H.highlight_html(text, hits, psg.spans, dom_id=f"txt{abs(hash(did)) % 10**8}",
                             height_px=height, kinds=kinds), unsafe_allow_javascript=True)
    return H.normalize_for_match(text)


def evidence_note(value: str, norm_text: str) -> None:
    if value.strip() and norm_text and not H.evidence_in_text(value, norm_text):
        st.caption(":orange[Not found verbatim in the decision text. Check for typos; "
                   "saving is still allowed.]")


YESNO = [H.YES, H.NO]

#: Simple-form questions (D-041, D-044). The wording shown to coders is read from the
#: rulebook's own headings at run time (see :func:`rulebook_questions`), so humans and the
#: LLM labeller see exactly the same question text. These are only the question ids.
SIMPLE_A = (("a_fabricated", "fabricated", "A1"), ("a_misrepresented", "misrepresented", "A2"),
            ("a_false_quote", "false_quote", "A3"))
SIMPLE_B = (("b_duty", "B1"), ("b_read", "B2"), ("b_quote", "B3"))
RULEBOOK = ROOT / "docs" / "rulebook.md"


def rulebook_questions(text: str) -> dict[str, str]:
    """Question wording from the rulebook: ``{"A1": "A1. Fabricated: …?", "S1": "S1. Exclude", …}``.

    Taken from the ``### A1. …`` / ``### B1. …`` headings and the ``**S1. Exclude**`` /
    ``**S2. Derivative**`` lead-ins, verbatim apart from the Markdown markers.
    """
    import re as _re
    out: dict[str, str] = {}
    for m in _re.finditer(r"^### ((?:A|B)[1-3])\. (.+?)\s*$", text, _re.M):
        out[m.group(1)] = f"{m.group(1)}. {m.group(2)}"
    for m in _re.finditer(r"^\*\*(S[12])\. ([^*]+)\*\*:? ?(.*?)(?:\. |$)", text, _re.M):
        out[m.group(1)] = f"{m.group(1)}. {m.group(2).strip()}: {m.group(3).strip()}"
    return out


def _questions(ctx: Ctx) -> dict[str, str]:
    try:
        q = rulebook_questions(ctx.store.guard.read_text(RULEBOOK))
    except (FileNotFoundError, BlindingViolation):
        q = {}
    missing = [k for k in ("S1", "S2", "A1", "A2", "A3", "B1", "B2", "B3") if k not in q]
    if missing:
        st.error(f"docs/rulebook.md is missing question heading(s) {missing}; the form cannot be shown.")
        st.stop()
    return q


def simple_step1_form(ctx: Ctx, did: str, locked: bool, norm_text: str) -> None:
    """The 7-question form (D-042; docs/rulebook.md)."""
    ss = st.session_state
    disabled = locked and not ss.get("amend_mode")
    q = _questions(ctx)
    see = "Full rule and examples: rulebook (bottom of the page), question "
    st.markdown("#### 0. Scope")
    st.checkbox(q["S1"], key=H.S_EXCLUDED, disabled=disabled, help=see + "S1.")
    excluded = bool(ss.get(H.S_EXCLUDED))
    if excluded:
        st.info("Excluded: nothing else to answer. Say briefly why in Notes.")
    else:
        st.checkbox(q["S2"], key=H.S_DERIVATIVE, disabled=disabled, help=see + "S2.")
        st.markdown("#### A. Errors the court found")
        for qid, cat, num in SIMPLE_A:
            st.radio(q[num], YESNO, format_func=lab, index=None, key=H.s_q_key(qid), horizontal=True,
                     disabled=disabled, help=see + num + ".")
            if ss.get(H.s_q_key(qid)) == H.YES:
                st.text_area("Paste the court's sentence", key=H.a_ev_key(cat), height=70, disabled=disabled)
                evidence_note(ss.get(H.a_ev_key(cat)) or "", norm_text)
        st.markdown("#### B. Duty the court imposed on this lawyer")
        for qid, num in SIMPLE_B:
            if qid != "b_duty" and ss.get(H.s_q_key("b_duty")) != H.YES:
                continue
            st.radio(q[num], YESNO, format_func=lab, index=None, key=H.s_q_key(qid), horizontal=True,
                     disabled=disabled, help=see + num + ".")
            if ss.get(H.s_q_key(qid)) == H.YES:
                st.text_area("Paste the duty sentence", key=H.s_bev_key(qid), height=70, disabled=disabled)
                evidence_note(ss.get(H.s_bev_key(qid)) or "", norm_text)
        checks = step1_payload(ss)["variable_b"]["checks"]
        st.markdown(f"Derived duty level: **{H.simple_level_label(checks)}** "
                    "(none < check < read < quote)")
    st.checkbox("Flag for discussion (say which rule did not fit in Notes)", key=H.S_FLAG, disabled=disabled)
    st.text_area("Notes (optional)", key=H.S_NOTES, height=60, disabled=disabled)
    _step1_buttons(locked)


def _step1_buttons(locked: bool) -> None:
    ss = st.session_state
    problems = validate_step1(normalize_step1(step1_payload(ss)))
    if not locked:
        if problems:
            st.caption("Still missing: " + "; ".join(H.friendly_problems(problems)))
        st.button("Save Step 1", type="primary", key="save_step1", on_click=cb_save_step1,
                  shortcut="Ctrl+Enter", help="Ctrl+Enter. Incomplete answers are saved as a draft.")
    elif ss.get("amend_mode"):
        st.text_area("Reason for amending Step 1 (required)", key="amend_reason", height=70)
        st.button("Save amendment", type="primary", key="save_amend", on_click=cb_save_amend)


def step1_form(ctx: Ctx, did: str, locked: bool, norm_text: str) -> None:
    ss = st.session_state
    if ss.get("_form") == FORM_SIMPLE:
        simple_step1_form(ctx, did, locked, norm_text)
        return
    disabled = locked and not ss.get("amend_mode")
    st.markdown("#### Variable A: errors the court found")
    st.multiselect("Error categories (select all that apply)", list(VARIABLE_A_OPTIONS), format_func=lab,
                   key=H.A_CATS, disabled=disabled, help=HELP["a_cats"])
    for c in ss.get(H.A_CATS) or []:
        if c in CORE_CATEGORIES + ("other",):
            st.text_area(f"Supporting sentence for '{H.SHORT_CATEGORY[c]}' (paste from the text)",
                         key=H.a_ev_key(c), height=80, disabled=disabled)
            evidence_note(ss.get(H.a_ev_key(c)) or "", norm_text)
    if "other" in (ss.get(H.A_CATS) or []):
        st.text_input("Describe the 'other' error (start with a tag, e.g. [wrong_citation])",
                      key=H.A_OTHER_DESC, disabled=disabled)
    if "cannot_determine" in (ss.get(H.A_CATS) or []):
        st.caption("If the court found **no** AI error (e.g. it rejected the allegation), write "
                   "`[no_error_found]` in Notes (old pilot rule A9).")

    st.markdown("#### Variable B: verification the court prescribed")
    st.multiselect("Checks the court said the lawyer should have performed", list(VARIABLE_B_LEVELS),
                   format_func=lab, key=H.B_CHECKS, disabled=disabled, help=HELP["checks"])
    checks = list(ss.get(H.B_CHECKS) or [])
    if "none_stated" in checks and len(checks) > 1:
        st.error("'None stated' cannot be combined with other checks.")
    if "none_stated" in checks:
        st.caption("If the court describes errors but prescribes no check, add "
                   "`[duty_implied_only]` to Notes (B7).")
    mx = max_b_level(checks) if checks else None
    st.markdown(f"Derived maximum (Variable B): **{lab(mx) if mx else 'nothing selected yet'}**")
    if mx and mx != "none_stated":
        c1, c2 = st.columns(2)
        c1.radio("Explicit or inferred?", list(EXPLICITNESS), format_func=lab, index=None,
                 key=H.B_EXPLICIT, horizontal=True, disabled=disabled, help=HELP["explicit"])
        c2.radio("Imposed or only mentioned?", list(IMPOSED_OR_MENTIONED), format_func=lab, index=None,
                 key=H.B_IMPOSED, horizontal=True, disabled=disabled, help=HELP["imposed"])
        if ss.get(H.B_IMPOSED) == "mentioned":
            st.info("Only mentioned: under the old pilot rules this decision counts as 'none stated' in the "
                    "main analysis. Code the checks of the mentioned standard anyway.")
        st.multiselect("Source of the duty", list(DUTY_SOURCES), format_func=lab, key=H.B_SOURCE,
                       disabled=disabled)
        st.text_area("Supporting sentence(s) for the duty (paste from the text)", key=H.B_EVIDENCE,
                     height=90, disabled=disabled)
        evidence_note(ss.get(H.B_EVIDENCE) or "", norm_text)

    st.markdown("#### Other fields")
    c1, c2 = st.columns(2)
    c1.radio("Court required or discussed disclosure/certification of AI use?", [H.YES, H.NO],
             format_func=lab, index=None, key=H.O_DISCLOSURE, horizontal=True, disabled=disabled)
    c2.radio("Your confidence", list(CONFIDENCE_LEVELS), format_func=lab, index=None, key=H.O_CONF,
             horizontal=True, disabled=disabled)
    st.multiselect("Sanction type (select all that apply; 'None' if none)", list(SANCTION_TYPES),
                   format_func=lab_sanction, key=H.O_SANCTION, disabled=disabled)
    if "none" in (ss.get(H.O_SANCTION) or []) and len(ss.get(H.O_SANCTION) or []) > 1:
        st.warning("'None' should be the only sanction selected (old pilot rules, section 4).")
    st.text_input("AI tool named AND confirmed by the court (blank if none)", key=H.O_TOOL,
                  disabled=disabled)
    c1, c2 = st.columns(2)
    c1.checkbox("Flag for discussion", key=H.O_FLAG, disabled=disabled)
    c2.checkbox("Several filers (only the lawyer coded)", key=H.O_MULTI, disabled=disabled)
    st.text_area("Notes", key=H.O_NOTES, height=70, disabled=disabled, help=HELP["notes"])
    _step1_buttons(locked)


def step2_panel(ctx: Ctx, did: str, stt: Any) -> None:
    ss = st.session_state
    st.markdown("### Step 2: Charlotin's labels")
    if not stt.locked:
        if not stt.blind_complete:
            st.caption("Available after a complete Step 1 is saved.")
            return
        st.write("Step 1 is saved. Revealing Charlotin's labels **locks Step 1**; later changes "
                 "need a reason and are stored as an amendment.")
        if dirty1():
            st.caption("Reveal is greyed out because you changed Step 1 since saving. Press "
                       "'Save Step 1' first, so the blind answers on record are the ones you see.")
        st.button("Reveal Charlotin's labels (locks Step 1)", key="reveal", on_click=cb_reveal,
                  disabled=dirty1())
        return
    try:
        ch = ctx.data.charlotin(did, ctx.store)
    except H.MissingInput as e:
        st.error(str(e))
        return
    mapping = (ctx.cfg.get("charlotin") or {}).get("item_category_mapping") or {}
    rows = [{"maps to": H.item_category(it, mapping), "type": it.get("type", ""),
             "subtype": it.get("subtype", ""), "description": it.get("description", "")}
            for it in ch["items"]]
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.caption("Charlotin lists no hallucination items for this decision.")
    blind_cats = set(((stt.blind or {}).get("variable_a") or {}).get("categories") or [])
    for c in CORE_CATEGORIES:
        present = ch["values"][c]
        st.markdown(f"**{lab(c)}**: Charlotin says **{'PRESENT' if present else 'ABSENT'}**; "
                    f"your blind Step 1 said {'present' if c in blind_cats else 'absent'}.")
        c1, c2 = st.columns([1, 3])
        c1.radio(f"Accept or Reject for '{H.SHORT_CATEGORY[c]}'", list(CHARLOTIN_JUDGMENTS),
                 format_func=lab, index=None,
                 key=H.c_judgment_key(c), horizontal=True, label_visibility="collapsed")
        c2.text_area(f"Rationale for rejecting '{H.SHORT_CATEGORY[c]}' (required if you reject)",
                     key=H.c_rationale_key(c),
                     height=68, label_visibility="collapsed",
                     placeholder="Rationale (required if you reject); cite the sentence")
    problems = validate_step2({"charlotin": _charlotin_payload(ctx, did)})
    if problems:
        st.caption("Still missing: " + "; ".join(H.friendly_problems(problems)))
    st.button("Save Step 2", type="primary", key="save_step2", on_click=cb_save_step2)


def decision_screen(ctx: Ctx) -> None:
    ss = st.session_state
    did = ctx.did
    states = ctx.store.states(ctx.order)
    sidebar(ctx, states)
    for kind, msg in ss.pop("_flash", []):
        getattr(st, kind)(msg)
    if ctx.store.corrupt_lines:
        st.warning(f"Your autosave file has {len(ctx.store.corrupt_lines)} unreadable line(s) "
                   f"(lines {ctx.store.corrupt_lines}); they are ignored, nothing was deleted.")
    stt = states[did]
    m = ss["meta"][did]
    st.markdown(f"### {m.get('case_name', '')}")
    secs = int(elapsed())
    st.caption(f"Decision {ss['idx'] + 1} of {len(ctx.order)} | ID {did} | {m.get('court_raw', '')} | "
               f"{m.get('date', '')} | court level: {m.get('court_level', '') or 'unknown'} "
               f"({m.get('court_category', '')}) | status {STATUS_TEXT[stt.status]} | "
               f"time on this decision {secs // 60}m {secs % 60:02d}s (since opened or last save)")
    left, right = st.columns([3, 2], gap="medium")
    with left:
        norm = text_pane(ctx, did)
    with right:
        st.markdown("### Step 1: blind coding")
        if stt.locked:
            st.info("Step 1 is locked because Charlotin's labels were revealed. Your blind answers "
                    "are kept. To change something, tick 'Amend Step 1' and give a reason.")
            st.checkbox("Amend Step 1", key="amend_mode", on_change=cb_amend_toggle)
            if stt.amend:
                st.caption(f"Showing your latest amendment (reason: {stt.amend.get('amend_reason')}).")
        step1_form(ctx, did, stt.locked, norm)
        st.divider()
        step2_panel(ctx, did, stt)
        if stt.done:
            st.success("This decision is complete. Use Next (Alt+Right) to continue.")
    with st.expander("Rulebook (reference)"):
        try:
            st.markdown(ctx.store.guard.read_text(RULEBOOK))
        except (FileNotFoundError, BlindingViolation):
            st.caption("docs/rulebook.md not found.")


def is_local_ip(ip: str) -> bool:
    """True for loopback addresses: 127.x.x.x, ::1, localhost and IPv4-mapped ::ffff:127.x.x.x."""
    ip = ip.strip().lower()
    if ip.startswith("::ffff:"):
        ip = ip[len("::ffff:"):]
    return ip in ("::1", "localhost") or ip.startswith("127.")


def main() -> None:
    st.set_page_config(page_title="Hand-coding app", layout="wide")
    # Only the person at this computer may use this app: another device on the same
    # network could otherwise pick the other coder's ID. (Defence in depth; also
    # launch with --server.address 127.0.0.1, as `make code` does.)
    ip = st.context.ip_address
    if isinstance(ip, str) and ip and not is_local_ip(ip):
        st.error("This coding app only accepts connections from this computer (localhost).")
        st.stop()
    cfg = get_cfg()
    args = parse_launch_args()
    if "coder_id" not in st.session_state:
        launch_screen(cfg, args)
    ctx = init_session(cfg)
    if ctx is not None:
        decision_screen(ctx)


main()
