"""Publication figures for the paper (scripts/15_figures.py).

Every figure reads only stored result files (results/analysis/*.csv and the agreement /
LLM-gate tables); nothing is recomputed except Wilson intervals that are already in the
files and simple sums of stored counts. Each ``fig*`` function takes the input path(s) and
an output directory, writes ``<name>.png`` (300 dpi) and ``<name>.pdf``, and returns
``(paths_written, numbers_shown)`` so the numbers can be logged and cross-checked.

Style: one sans face, hairline recessive axes, thin marks, a single accent hue
(categorical slot 1, blue) with slot 2 (orange) as the only second hue, and a secondary
encoding (marker shape / fill) wherever colour carries a distinction.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

# ---- palette (reference instance, dataviz skill references/palette.md; light mode, print) ----
BLUE = "#257de0"        # categorical slot 1 / sequential step 450
BLUE_LIGHT = "#84b9f3"  # sequential step 250 (lightest ordinal step that clears 2:1 on white)
ORANGE = "#f47230"      # categorical slot 2
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
NEUTRAL_FILL = "#efefef"
SEQ_RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

THRESHOLD = 0.7
FIGURE_NAMES = ("fig1_flow", "fig2_crosstab", "fig3_rates", "fig4_trend", "fig5_agreement")


def apply_style() -> None:
    """Set matplotlib rcParams for print figures (embedded TrueType fonts, recessive chrome)."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.6,
        "axes.labelcolor": INK_2,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3,
        "ytick.major.size": 0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.hashsalt": "cs283",
        "figure.dpi": 100,
        "savefig.dpi": 300,
    })


def _save(fig: plt.Figure, out_dir: Path, name: str) -> list[Path]:
    """Write PNG (300 dpi) and PDF with fixed metadata so reruns are byte-stable where possible."""
    out_dir.mkdir(parents=True, exist_ok=True)
    png, pdf = out_dir / f"{name}.png", out_dir / f"{name}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.05, metadata={"Software": None})
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.05,
                metadata={"CreationDate": None, "ModDate": None, "Producer": None, "Creator": None})
    plt.close(fig)
    return [png, pdf]


def _pct(x: float, nd: int = 1) -> str:
    return f"{100 * x:.{nd}f}%"


# ---------------------------------------------------------------------------
# Figure 1: sample flow
# ---------------------------------------------------------------------------
FLOW_LABELS = {
    "1_us": ("US court", "not a US court"),
    "2_lawyer": ("Lawyer among parties", "no lawyer among listed parties"),
    "3_court_scope": ("Judicial body", "agency, arbitration or bar discipline"),
    "4_text_retrievable": ("Decision text retrieved", "no retrievable decision text"),
    "4b_english_text": ("English text", "text likely not English"),
    "coded": ("Coded", "not coded (practice decisions)"),
    "in_scope": ("In scope", "not a ruling about a lawyer's filing"),
    "states_duty": ("States a verification duty", "no duty stated (kept in the error × duty table)"),
}
# Short notes for the two analysis populations (highlighted in the accent colour).
FLOW_NOTES = {
    "in_scope": "population for the error × duty cross-tabulation",
    "states_duty": "denominator of the mismatch rate",
}


def flow_steps(attrition: pd.DataFrame) -> pd.DataFrame:
    """Return the flow rows (label, n, removed, reason) starting from the snapshot."""
    a = attrition.reset_index(drop=True)
    rows = [{"step": "snapshot", "label": "Charlotin database snapshot", "n": int(a.loc[0, "n_in"]),
             "removed": None, "reason": ""}]
    for _, r in a.iterrows():
        if pd.isna(r["n_out"]):
            continue
        label, reason = FLOW_LABELS.get(str(r["step"]), (str(r["step"]), str(r["reason"])))
        rows.append({"step": str(r["step"]), "label": label, "n": int(r["n_out"]),
                     "removed": int(r["n_removed"]), "reason": reason})
    return pd.DataFrame(rows)


#: Short box labels and removal reasons for the compact left-to-right layout.
FLOW_SHORT = {
    "snapshot": ("Charlotin\nsnapshot", ""),
    "1_us": ("US\ncourt", "not a\nUS court"),
    "2_lawyer": ("Lawyer\nis a party", "no lawyer\namong parties"),
    "3_court_scope": ("Judicial\nbody", "agency or\nbar body"),
    "4_text_retrievable": ("Text\nretrieved", "no\ntext"),
    "4b_english_text": ("English\ntext", "not\nEnglish"),
    "coded": ("Coded", "practice\nset"),
    "in_scope": ("In\nscope", "not about\na filing"),
    "states_duty": ("States\na duty", "no duty\nstated"),
}


def fig1_flow(attrition_csv: Path, out_dir: Path) -> tuple[list[Path], dict[str, Any]]:
    """Left-to-right flow chart: one box per step (label + n) joined by arrows, with the
    number removed at each step hanging below its arrow. Drawn in inch coordinates on a
    canvas just under 6.5 in wide, so font sizes are true print sizes at 6.5 in. The two
    analysis populations (in scope; states a duty) are highlighted."""
    apply_style()
    steps = flow_steps(pd.read_csv(attrition_csv))
    n = len(steps)
    W = 6.38
    gap = 0.17                                        # horizontal gap between boxes (arrow length)
    bw = (W - 0.10 - gap * (n - 1)) / n               # box width
    bh, title_h, drop, rh = 0.50, 0.26, 0.20, 0.36    # box height, title, arrow drop, removal box height
    H = title_h + bh + drop + rh + 0.06
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    fig.text(0.05 / W, 1 - 0.03 / H, "Sample flow: Charlotin snapshot to analysed decisions",
             ha="left", va="top", fontsize=9, fontweight="bold", color=INK)
    arrow_kw = dict(arrowstyle="-|>,head_length=0.3,head_width=0.15", color=INK_2, lw=0.8,
                    shrinkA=0, shrinkB=0, mutation_scale=9)
    y_top = H - title_h
    y0 = y_top - bh
    prev_right = None
    for k, (_, r) in enumerate(steps.iterrows()):
        x0 = 0.05 + k * (bw + gap)
        hi = r["step"] in FLOW_NOTES
        ax.add_patch(FancyBboxPatch((x0, y0), bw, bh, boxstyle="round,pad=0,rounding_size=0.04",
                                    facecolor=SEQ_RAMP[1] if hi else "white",
                                    edgecolor=BLUE if hi else AXIS, linewidth=1.2 if hi else 0.8))
        label, reason = FLOW_SHORT.get(r["step"], (r["label"], r["reason"]))
        ax.text(x0 + bw / 2, y0 + bh * 0.64, label, ha="center", va="center", fontsize=7,
                color=INK, linespacing=1.05, fontweight="bold" if hi else "normal")
        ax.text(x0 + bw / 2, y0 + bh * 0.17, f"{r['n']:,}", ha="center", va="center", fontsize=7.5,
                fontweight="bold", color=INK)
        if prev_right is not None:
            ym = y0 + bh / 2
            ax.add_patch(FancyArrowPatch((prev_right, ym), (x0, ym), **arrow_kw))
            xm = (prev_right + x0) / 2
            ax.add_patch(FancyArrowPatch((xm, ym), (xm, y0 - drop), **arrow_kw))
            rw = bw + gap - 0.04
            ax.add_patch(FancyBboxPatch((xm - rw / 2, y0 - drop - rh), rw, rh,
                                        boxstyle="round,pad=0,rounding_size=0.03",
                                        facecolor=NEUTRAL_FILL, edgecolor="none"))
            ax.text(xm, y0 - drop - rh / 2, f"\u2212{int(r['removed']):,}\n{reason}", ha="center", va="center",
                    fontsize=6.5, color=INK_2, linespacing=1.05)
        prev_right = x0 + bw
    numbers = {r["label"]: {"n": int(r["n"]), "removed": None if pd.isna(r["removed"]) else int(r["removed"])}
               for _, r in steps.iterrows()}
    return _save(fig, out_dir, "fig1_flow"), numbers


# ---------------------------------------------------------------------------
# Figure 2: cross-tabulation
# ---------------------------------------------------------------------------
CT_ROWS = [
    ("fabricated only (no misrepresented/false_quote)", "Fabricated only"),
    ("misrepresented", "Misrepresented holding"),
    ("false_quote", "False quotation"),
    ("misrepresented or false_quote", "Misrepresented or false quote"),
]
CT_COLS = [("none_stated", "None stated"), ("existence", "Check"), ("support", "Read"), ("quotation", "Quote")]
MISMATCH_ROWS = {"misrepresented", "false_quote", "misrepresented or false_quote"}


def crosstab_matrix(ct: pd.DataFrame) -> pd.DataFrame:
    """Rows/columns used in figure 2; 'Check' = existence + citation (citation is 0 in practice)."""
    c = ct.set_index("error_category")
    out = []
    for key, lab in CT_ROWS:
        r = c.loc[key]
        out.append({"row_key": key, "row": lab, "None stated": int(r["none_stated"]),
                    "Check": int(r["existence"]) + int(r.get("citation", 0)),
                    "Read": int(r["support"]), "Quote": int(r["quotation"]),
                    "duty_total": int(r["total_states_duty"]), "total": int(r["total"])})
    return pd.DataFrame(out)


def fig2_crosstab(crosstab_csv: Path, out_dir: Path) -> tuple[list[Path], dict[str, Any]]:
    apply_style()
    m = crosstab_matrix(pd.read_csv(crosstab_csv))
    duty_cols = ["Check", "Read", "Quote"]
    for col in duty_cols + ["None stated"]:
        if col in duty_cols:
            m[f"{col}_pct"] = m[col] / m["duty_total"]
    nr = len(m)
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    # x positions: none stated set apart from the duty columns by a gap
    xs = {"None stated": 0.0, "Check": 1.35, "Read": 2.35, "Quote": 3.35}
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq_blue", SEQ_RAMP[1:7])
    yrow = {i: (nr - 1 - i) + (0.25 if i < nr - 1 else 0.0) for i in range(nr)}  # gap before the union row
    numbers: dict[str, Any] = {}
    for i, r in m.iterrows():
        yy = yrow[i]
        numbers[r["row"]] = {}
        for col, xx in xs.items():
            v = int(r[col])
            if col == "None stated":
                fc, tc = NEUTRAL_FILL, INK_2
                txt = f"{v}"
                numbers[r["row"]][col] = v
            else:
                p = float(r[f"{col}_pct"]) if r["duty_total"] else 0.0
                fc = cmap(p / 0.6 if p < 0.6 else 1.0)
                tc = "white" if p >= 0.36 else INK
                txt = f"{v}\n{_pct(p, 0)}"
                numbers[r["row"]][col] = {"n": v, "row_pct_of_duty_stating": round(100 * p, 1)}
            ax.add_patch(Rectangle((xx - 0.48, yy - 0.46), 0.96, 0.92, facecolor=fc, edgecolor="white", linewidth=2))
            ax.text(xx, yy, txt, ha="center", va="center", color=tc, fontsize=8, linespacing=1.15)
            if col == "Check" and r["row_key"] in MISMATCH_ROWS:
                ax.add_patch(Rectangle((xx - 0.45, yy - 0.43), 0.90, 0.86, facecolor="none",
                                       edgecolor=ORANGE, linewidth=2.0, linestyle=(0, (1, 0))))
        numbers[r["row"]]["duty_stating_total"] = int(r["duty_total"])
        ax.text(xs["Quote"] + 0.62, yy, f"n = {int(r['duty_total'])}", ha="left", va="center", color=INK_2, fontsize=7.5)
    ax.set_xlim(-0.55, 4.25)
    ax.set_ylim(-0.6, nr - 1 + 0.25 + 0.6)
    ax.set_xticks(list(xs.values()), list(xs.keys()))
    ax.xaxis.set_ticks_position("top")
    ax.tick_params(axis="x", length=0, labelcolor=INK, pad=3)
    ax.set_yticks([yrow[i] for i in range(nr)], m["row"].tolist())
    for s in ax.spines.values():
        s.set_visible(False)
    ax.text(xs["Read"], nr - 1 + 0.25 + 1.05, "Highest prescribed duty (duty-stating decisions)", ha="center",
            va="bottom", color=INK_2, fontsize=7.5)
    ax.text(xs["None stated"], nr - 1 + 0.25 + 1.05, "Not in denominator", ha="center", va="bottom",
            color=INK_2, fontsize=7.5)
    ax.set_title("Error found by the court × highest verification duty it prescribes", pad=30)
    fig.text(0.0, -0.02,
             "Cells: count, and % of the row's duty-stating decisions (n at right). Orange outline: mismatch cells "
             "(error needs reading, duty stops at a check).\nRows 2–3 overlap (a decision can have both); "
             "row 4 counts each decision once. Check = existence or citation (citation never coded).",
             ha="left", va="top", color=INK_2, fontsize=7, transform=ax.transAxes)
    return _save(fig, out_dir, "fig2_crosstab"), numbers


# ---------------------------------------------------------------------------
# Figure 3: forest plot of rates
# ---------------------------------------------------------------------------
RATE_GROUPS: list[tuple[str, list[tuple[str, str]]]] = [
    ("", [
        ("main", "All decisions that state a duty"),
        ("restricted", "Those with a misrepresented holding or false quote"),
    ]),
    ("", [
        ("hand-coded only", "Hand-coded decisions only"),
        ("courts present throughout", "Courts present in both 2025 and 2026"),
    ]),
    ("", [
        ("stretch: none_stated as mismatch", "If no stated duty counts as a mismatch"),
    ]),
]
#: Robustness rows summarised in one note under Figure 3 (they stay close to the main rate).
RATE_NOTE_ROWS: tuple[str, ...] = (
    "trial courts",
    "appellate courts",
    "excluding LLM labels with unresolved Variable B evidence",
    "excluding derivative decisions ([derivative_decision], D-036)",
    "stretch: mixed-party rows excluded",
    "mentioned duties count as duties (raw B)",
    "Charlotin 'Alleged' rows excluded",
)


def fig3_rates(robustness_csv: Path, out_dir: Path) -> tuple[list[Path], dict[str, Any]]:
    apply_style()
    rb = pd.read_csv(robustness_csv).set_index("variant")
    rows: list[dict[str, Any]] = []
    skipped: list[str] = []
    for gi, (gname, items) in enumerate(RATE_GROUPS):
        present = [(k, lab) for k, lab in items if k in rb.index and pd.notna(rb.loc[k, "rate"]) and rb.loc[k, "n"] > 0]
        skipped += [k for k, _ in items if k in rb.index and (pd.isna(rb.loc[k, "rate"]) or rb.loc[k, "n"] == 0)]
        if not present:
            continue
        if gname:
            rows.append({"header": gname, "group": gi})
        for k, lab in present:
            r = rb.loc[k]
            rows.append({"key": k, "label": lab, "group": gi, "rate": float(r["rate"]), "lo": float(r["ci_low"]),
                         "hi": float(r["ci_high"]), "k": int(r["k"]), "n": int(r["n"])})
    skipped += [v for v in rb.index if pd.isna(rb.loc[v, "rate"]) or rb.loc[v, "n"] == 0
                if v not in skipped]
    nrow = len(rows)
    fig, ax = plt.subplots(figsize=(7.0, 0.27 * nrow + 0.9))
    y = np.arange(nrow)[::-1].astype(float)
    main_rate = float(rb.loc["main", "rate"]) if "main" in rb.index else None
    if main_rate is not None:
        ax.axvline(main_rate, color=AXIS, linewidth=0.8, zorder=0)
    ax.grid(axis="x", zorder=0)
    ax.set_axisbelow(True)
    labels, numbers = [], {}
    last_group = len(RATE_GROUPS) - 1
    for yi, r in zip(y, rows):
        if "header" in r:
            labels.append(r["header"])
            continue
        labels.append(r["label"])
        diff_denom = r["group"] == last_group
        headline = r["group"] == 0
        col = ORANGE if diff_denom else (BLUE if headline else INK_2)
        marker = "D" if diff_denom else "o"
        ax.plot([r["lo"], r["hi"]], [yi, yi], color=col, linewidth=1.6 if headline else 1.2, solid_capstyle="round")
        ax.plot([r["rate"]], [yi], marker=marker, markersize=6.5 if headline else 5.5, color=col,
                markeredgecolor="white", markeredgewidth=1.2, linestyle="none", zorder=3)
        ax.text(1.02, yi, f"{_pct(r['rate'])}", transform=ax.get_yaxis_transform(), ha="left", va="center",
                color=INK, fontsize=8.5, fontweight="bold" if headline else "normal")
        numbers[r["label"]] = {"rate_pct": round(100 * r["rate"], 1), "ci_pct": [round(100 * r["lo"], 1),
                               round(100 * r["hi"], 1)], "k": r["k"], "n": r["n"]}
    ax.set_yticks(y, labels)
    for t, r in zip(ax.get_yticklabels(), rows):
        if "header" in r:
            t.set_fontweight("bold")
            t.set_color(ORANGE if r["group"] == last_group else INK)
            t.set_fontsize(7.8)
        else:
            t.set_fontsize(7.8)
    # Separate the different-denominator block with a hairline
    hdr_last = [yi for yi, r in zip(y, rows) if r.get("header") and r["group"] == last_group]
    if hdr_last:
        ax.axhline(hdr_last[0] + 0.5, color=AXIS, linewidth=0.6)
    ax.set_xlim(0, 0.8)
    ax.set_ylim(-0.7, nrow - 0.3)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Mismatch rate")
    ax.spines["left"].set_visible(False)
    ax.set_title("Mismatch rate, with robustness checks", pad=10)
    other = [float(rb.loc[k, "rate"]) for k in RATE_NOTE_ROWS if k in rb.index and pd.notna(rb.loc[k, "rate"])]
    note = "Lines: 95% confidence intervals. Vertical line: main estimate."
    if other:
        note += (f" Seven further checks (trial or appellate courts only; dropping uncertain or derivative "
                 f"decisions) give {_pct(min(other))}\u2013{_pct(max(other))}.")
    numbers["_note_range_pct"] = [round(100 * min(other), 1), round(100 * max(other), 1)] if other else None
    # fixed distance below the axis (points), so the note never meets the x-axis label
    ax.annotate(note, xy=(0, 0), xycoords="axes fraction", xytext=(0, -34), textcoords="offset points",
                ha="left", va="top", color=INK_2, fontsize=7, wrap=True)
    return _save(fig, out_dir, "fig3_rates"), numbers


# ---------------------------------------------------------------------------
# Figure 4: trend
# ---------------------------------------------------------------------------
def period_bounds(label: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """'2025Q3' -> (2025-07-01, 2025-10-01); '2025H1' -> (2025-01-01, 2025-07-01)."""
    s = str(label)
    year = int(s[:4])
    if s[4] == "Q":
        q = int(s[5])
        start = pd.Timestamp(year, 3 * (q - 1) + 1, 1)
        return start, start + pd.DateOffset(months=3)
    if s[4] == "H":
        h = int(s[5])
        start = pd.Timestamp(year, 6 * (h - 1) + 1, 1)
        return start, start + pd.DateOffset(months=6)
    raise ValueError(f"unrecognised period label {label!r}")


def fig4_trend(trend_csv: Path, out_dir: Path, overall_rate: float | None = None) -> tuple[list[Path], dict[str, Any]]:
    apply_style()
    tr = pd.read_csv(trend_csv)
    bounds = [period_bounds(p) for p in tr["period"]]
    mid = np.array([(a + (b - a) / 2).toordinal() for a, b in bounds], dtype=float)
    low = tr["low_n"].astype(str).str.lower().eq("true").to_numpy()
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    off = 9.0  # days: keep the two series' CIs from overlapping
    series = [("support_error", "Share with a misrepresented holding or false quote", ORANGE, "s", +off),
              ("mismatch", "Mismatch share (error needs reading, duty stops at a check)", BLUE, "o", -off)]
    for key, lab, col, mk, dx in series:
        x = mid + dx
        s, lo, hi = tr[f"share_{key}"].to_numpy(), tr[f"{key}_ci_low"].to_numpy(), tr[f"{key}_ci_high"].to_numpy()
        ok = ~low
        ax.plot(x[ok], s[ok], color=col, linewidth=1.6 if key == "mismatch" else 1.2, zorder=2,
                alpha=1.0 if key == "mismatch" else 0.8)
        for xi, si, li, hi_, lw in zip(x, s, lo, hi, low):
            ax.plot([xi, xi], [li, hi_], color=col, linewidth=1.0, alpha=0.35 if lw else 0.75, zorder=2)
            ax.plot([xi], [si], marker=mk, markersize=6, linestyle="none", zorder=3,
                    color="white" if lw else col, markeredgecolor=col, markeredgewidth=1.3)
        ax.plot([], [], color=col, marker=mk, markersize=6, markeredgecolor="white", label=lab)
    ax.plot([], [], marker="o", markersize=6, linestyle="none", color="white", markeredgecolor=INK_2,
            label="Hollow marker: low-n period (n < 20 even after merging)")
    if overall_rate is not None:
        ax.axhline(overall_rate, color=BLUE, linewidth=0.7, linestyle=(0, (4, 3)), alpha=0.7, zorder=1)
        ax.text(mid[0] - 20, overall_rate + 0.015, f"pooled mismatch rate {_pct(overall_rate)}", color=BLUE,
                fontsize=7, ha="left", va="bottom")
    ax.set_ylim(-0.03, 1.05)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Share of duty-stating decisions (95% Wilson CI)")
    ax.set_xticks(mid, [f"{str(p)[:4]}\n{str(p)[4:]}\nn = {n}" for p, n in zip(tr["period"], tr["n"])], fontsize=7)
    ax.set_xlim(mid[0] - 60, mid[-1] + 60)
    for t, lw in zip(ax.get_xticklabels(), low):
        t.set_color(INK_2 if lw else INK)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=7.5, handlelength=2.2)
    ax.set_title("Mismatch share over time", pad=8)
    numbers = {str(r["period"]): {"n": int(r["n"]), "low_n": bool(lw),
                                  "mismatch": f"{int(r['k_mismatch'])}/{int(r['n'])} = {_pct(r['share_mismatch'])} "
                                              f"[{_pct(r['mismatch_ci_low'])}, {_pct(r['mismatch_ci_high'])}]",
                                  "misrep_or_false_quote": f"{int(r['k_support_error'])}/{int(r['n'])} = "
                                                           f"{_pct(r['share_support_error'])} "
                                                           f"[{_pct(r['support_error_ci_low'])}, {_pct(r['support_error_ci_high'])}]"}
               for (_, r), lw in zip(tr.iterrows(), low)}
    if overall_rate is not None:
        numbers["_pooled_mismatch_rate_pct"] = round(100 * overall_rate, 1)
    return _save(fig, out_dir, "fig4_trend"), numbers


# ---------------------------------------------------------------------------
# Figure 5: agreement by round
# ---------------------------------------------------------------------------
GATE_STATS = [
    ("Variable B level (none / check / read_or_quote)", "Duty level (3-level B)"),
    ("Variable A: fabricated", "Fabricated case"),
    ("Variable A: misrepresented", "Misrepresented holding"),
    ("Variable A: false_quote", "False quotation"),
]


def fig5_agreement(rounds: Sequence[Mapping[str, Any]], out_dir: Path) -> tuple[list[Path], dict[str, Any]]:
    """``rounds``: list of {"label", "path" (gate table CSV), "kind": "human"|"llm"} in chronological order."""
    apply_style()
    tables = []
    for r in rounds:
        g = pd.read_csv(r["path"]).set_index("statistic")
        tables.append(g)
    nst, nrd = len(GATE_STATS), len(rounds)
    fig, axes = plt.subplots(1, nst, figsize=(7.2, 0.42 * nrd + 1.2), sharey=True)
    y = np.arange(nrd)[::-1].astype(float)
    numbers: dict[str, Any] = {}
    for ax, (stat, title) in zip(axes, GATE_STATS):
        ax.axvline(THRESHOLD, color=INK, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
        ax.axvline(0, color=AXIS, linewidth=0.6, zorder=0)
        ax.grid(axis="x", zorder=0)
        ax.set_axisbelow(True)
        for yi, r, g in zip(y, rounds, tables):
            if stat not in g.index:
                continue
            row = g.loc[stat]
            v, lo, hi = float(row["value"]), float(row["ci_low"]), float(row["ci_high"])
            col = BLUE if r["kind"] == "human" else ORANGE
            mk = "o" if r["kind"] == "human" else "s"
            passed = v >= THRESHOLD
            ax.plot([lo, hi], [yi, yi], color=col, linewidth=1.2, alpha=0.8, solid_capstyle="round")
            ax.plot([v], [yi], marker=mk, markersize=6, linestyle="none", zorder=3,
                    color=col if passed else "white", markeredgecolor=col, markeredgewidth=1.3)
            ax.text(v, yi + 0.22, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=INK, zorder=4,
                    bbox={"boxstyle": "square,pad=0.08", "facecolor": "white", "edgecolor": "none"})
            numbers.setdefault(r["label"], {})[title] = {"kappa": round(v, 3), "ci": [round(lo, 3), round(hi, 3)],
                                                         "n": int(row["n"]), "result": str(row["result"])}
        ax.set_title(title, fontsize=8.2, loc="center", pad=4)
        ax.set_xlim(-0.35, 1.05)
        ax.set_xticks([0, 0.35, 0.7, 1.0], ["0", ".35", ".7", "1"])
        ax.spines["left"].set_visible(False)
        ax.set_ylim(-0.6, nrd - 0.2)
    axes[0].set_yticks(y, [r["label"] for r in rounds])
    for t, r in zip(axes[0].get_yticklabels(), rounds):
        t.set_fontsize(7.6)
    fig.supxlabel("Cohen's kappa (point estimate, 95% bootstrap percentile CI); dashed line: gate threshold 0.7",
                  fontsize=7.5, color=INK_2, y=0.02)
    fig.suptitle("Agreement on the gated statistics, by round", x=0.01, ha="left", fontsize=9.5, fontweight="bold",
                 color=INK, y=1.0)
    h = [plt.Line2D([], [], color=BLUE, marker="o", markersize=6, label="Human vs human (blind)"),
         plt.Line2D([], [], color=ORANGE, marker="s", markersize=6, label="Model vs agreed labels"),
         plt.Line2D([], [], color=INK_2, marker="o", markersize=6, linestyle="none", markerfacecolor="white",
                    label="Hollow: below 0.7 (fail)")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=3, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.9), w_pad=0.8, h_pad=0)
    return _save(fig, out_dir, "fig5_agreement"), numbers
