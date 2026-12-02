"""Rule-based classification of Charlotin US court strings.

Every rule is explicit and named; the first matching rule wins. Strings that match no
rule, or match only an *ambiguous* pattern, get ``court_category = "unknown"`` and are
written to ``results/court_level_unmatched.csv`` for manual review. Nothing is guessed.

Output fields (see :class:`CourtClass`):

* ``court_system``: federal / state / territorial / tribal / non_judicial / unknown
* ``court_level``: trial / appellate / unknown
* ``court_category``: federal_trial, federal_appellate, state_trial, state_appellate,
  bankruptcy, specialty, unknown. (Territorial courts map to the ``state_*`` categories,
  with ``court_system = territorial`` kept so they can be dropped.)
* ``specialty_type``: for ``specialty``: tax, claims, trade, jpml, agency, arbitration,
  disciplinary, land_use, tribal (empty otherwise)
* ``court_rule``: name of the rule that matched (or ``unmatched`` / ``ambiguous:<why>``)

The patterns were written by reading every distinct court string in the 2026-11-17
snapshot (Charlotin abbreviations: "D." / "N.D." = federal district; "<n>th Cir. CA" =
federal court of appeals; "CA <State>" = state Court of Appeals; "SC <State>" = Supreme
*or* Superior Court; "CC" = circuit / county / common pleas court). The rules are a
DEFAULT pending user confirmation.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass

US_STATES = [
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut",
    "Delaware", "Florida", "Georgia", "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa",
    "Kansas", "Kentucky", "Louisiana", "Maine", "Maryland", "Massachusetts", "Michigan",
    "Minnesota", "Mississippi", "Missouri", "Montana", "Nebraska", "Nevada", "New Hampshire",
    "New Jersey", "New Mexico", "New York", "North Carolina", "North Dakota", "Ohio",
    "Oklahoma", "Oregon", "Pennsylvania", "Rhode Island", "South Carolina", "South Dakota",
    "Tennessee", "Texas", "Utah", "Vermont", "Virginia", "Washington", "West Virginia",
    "Wisconsin", "Wyoming",
]
TERRITORIES = ["Puerto Rico", "Guam", "Northern Mariana Islands", "Virgin Islands"]

# Misspellings / variants seen in the snapshot, normalised before matching.
_ALIASES = {
    "Massachussetts": "Massachusetts",
    "Lousiana": "Louisiana",
    "Minnesotta": "Minnesota",
    "Hawai'i": "Hawaii",
    "NY": "New York",
    "N.Y.": "New York",
    "D.C.": "DC",
    "Kan.": "Kansas",
}

# States whose trial courts of general jurisdiction are called "Superior Court", so a bare
# "SC <State>" could be the Supreme Court (appellate) or the Superior Court (trial).
SUPERIOR_COURT_STATES = {
    "Alaska", "Arizona", "California", "Connecticut", "Delaware", "DC", "Georgia", "Indiana",
    "Maine", "Massachusetts", "New Hampshire", "New Jersey", "North Carolina", "Rhode Island",
    "Vermont", "Washington", "Guam",
}
# In New York the "Supreme Court" is the trial court of general jurisdiction.
SUPREME_IS_TRIAL = {"New York"}
# In Pennsylvania both the Supreme Court and the Superior Court are appellate.
SC_ALWAYS_APPELLATE = {"Pennsylvania"}

_STATE_ALT = "|".join(sorted((re.escape(s) for s in US_STATES + ["DC"]), key=len, reverse=True))
_TERR_ALT = "|".join(re.escape(s) for s in TERRITORIES)
_ORD = r"(?:\d+(?:st|nd|rd|th|d)?\.?|First|Second|Third|Fourth|Fifth|Sixth|Seventh|Eighth|Ninth|Tenth|Eleventh)"


@dataclass
class CourtClass:
    court_raw: str
    court_system: str
    court_level: str
    court_category: str
    specialty_type: str
    state: str
    court_rule: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


def normalise(raw: str) -> str:
    """NFKC, unify apostrophes/okina, collapse whitespace, apply known aliases."""
    s = unicodedata.normalize("NFKC", raw or "")
    s = s.replace("ʻ", "'").replace("‘", "'").replace("’", "'")
    s = re.sub(r"\s+", " ", s).strip()
    for a, b in _ALIASES.items():
        s = re.sub(rf"(?<![A-Za-z]){re.escape(a)}(?![A-Za-z])", b, s)
    return s


def _find_state(s: str) -> str:
    m = re.search(rf"\b({_STATE_ALT})\b", s)
    if m:
        return m.group(1)
    m = re.search(rf"\b({_TERR_ALT})\b", s)
    return m.group(1) if m else ""


# (rule name, regex, system, level, category, specialty_type). Order matters.
_SPECIALTY_RULES: list[tuple[str, str, str, str]] = [
    ("jpml", r"^J\.P\.M\.L\.$", "federal", "jpml"),
    ("fed_claims", r"Court of Federal Claims|Fed\. claims court", "federal", "claims"),
    ("intl_trade", r"Court of International Trade", "federal", "trade"),
    ("us_tax_court", r"^(US )?Tax Court$", "federal", "tax"),
    ("state_tax_court", rf"Tax Court", "state", "tax"),
    ("fed_agency", r"^(GAO\b.*|ASBCA|Armed Services Board of Contract Appeals|CBCA|NLRB|"
                   r"Federal Labor Relations Authority|USPTO|OCAHO|Copyright Claims Board)$", "non_judicial", "agency"),
    ("state_agency", r"^(California PERB|Pennsylvania OOR|LUBA \(Oregon\)|Admin Law Court, S\.C\.)$", "non_judicial", "agency"),
    ("disciplinary", r"Attorney Disciplinary Board|State Bar$", "non_judicial", "disciplinary"),
    ("arbitration", r"^(AAA Tribunal|JAMS|National Arbitration Forum.*)$", "non_judicial", "arbitration"),
    ("land_court", r"^Massachusetts Land Court$", "state", "land_use"),
    ("tribal", r"Nation Trial Court", "tribal", "tribal"),
]

_GENERAL_RULES: list[tuple[str, str, str, str]] = [
    # --- bankruptcy (federal) ---
    ("bankruptcy_bap", r"Cir\.? CA \(Bankruptcy\)$", "federal", "appellate"),
    ("bankruptcy_court", r"\(Bankruptcy\)$", "federal", "trial"),
    # --- federal appellate ---
    ("fed_circuit", r"^(CA )?(Fed\. Cir\.|Federal Circuit)$", "federal", "appellate"),
    ("circuit_ca", rf"^{_ORD} ?Cir\.? CA$|^CA {_ORD} ?Cir\.?$|^CA {_ORD} Circuit$|^{_ORD} Circuit CA$", "federal", "appellate"),
    # --- federal district ---
    ("sdny_abbrev", r"^SDNY$", "federal", "trial"),
    ("fed_district", rf"^([NSEWCM]\.? ?D\.?|[NSEWC]\.D|D\.) ?({_STATE_ALT}|{_TERR_ALT})$", "federal", "trial"),
    # --- territorial ---
    ("terr_supreme", r"^(TS Puerto Rico|Supreme Court, Northern Mariana Islands)$", "territorial", "appellate"),
    ("terr_superior", r"^Superior Court of Guam$", "territorial", "trial"),
    # --- state appellate (unambiguous) ---
    ("state_ca", rf"^(CA|AC|DCA|ICA|App\.|SCA) ({_STATE_ALT})\b", "state", "appellate"),
    ("state_ca_suffix", rf"^({_STATE_ALT}) (CA|C\.A\.|ICA)$", "state", "appellate"),
    ("state_court_of_appeals", rf"^(({_STATE_ALT}) Court of Appeals|Texas Court of Appeals.*|D\.C\. Court of Appeals)$", "state", "appellate"),
    ("ny_appellate", r"^App\. Div\..*\(New York\)$", "state", "appellate"),
    ("pa_superior_cmwlth", r"^(Pa\. Super\.|Cmwlth Pennsylvania)$", "state", "appellate"),
    ("fl_dca_bare", r"^Florida \(\d+d\)$", "state", "appellate"),
    ("sca_appellate_div", r"^SCA California \(.*\)$", "state", "appellate"),
    # --- state trial (unambiguous) ---
    ("chancery", rf"^({_STATE_ALT}) Ch\.$", "state", "trial"),
    ("state_district", rf"^(DC ({_STATE_ALT})|({_STATE_ALT}) DC)$", "state", "trial"),
    ("county_named_cc", r"(County|Montgomery) CC|^CC Copiah County|^Shelby County CC", "state", "trial"),
    ("ccp", r"CCCP$|^Ohio CCP$", "state", "trial"),
    ("judicial_district", r"^\d+(st|nd|rd|th) JD, ", "state", "trial"),
    ("named_superior", rf"(^Los Angeles SC, California$|^({_STATE_ALT}) Superior Court$)", "state", "trial"),
    ("ny_trial", r"^(Supreme Court, New York|Family Court New York|New York Civil Court|CC New York)$", "state", "trial"),
    ("delaware_cc", r"^Delaware CC$", "state", "trial"),
]

# Ambiguous patterns: recognised, but trial vs appellate cannot be told from the string.
_SC_PATTERN = rf"^(SC ({_STATE_ALT})|({_STATE_ALT}) SC)$"
# "CC Pennsylvania" may be Commonwealth Court (appellate) or Common Pleas (trial).
_CC_PATTERN = rf"^(CC ({_STATE_ALT})|({_STATE_ALT}) CC)$"
_CC_AMBIGUOUS_STATES = {"Pennsylvania"}


def classify(raw: str | None) -> CourtClass:
    """Classify one court string. Never guesses: unclear strings get category 'unknown'."""
    raw = raw if isinstance(raw, str) else ""
    s = normalise(raw)
    state = _find_state(s)

    def out(system: str, level: str, category: str, rule: str, spec: str = "") -> CourtClass:
        return CourtClass(raw, system, level, category, spec, state, rule)

    if not s:
        return out("unknown", "unknown", "unknown", "unmatched:empty")
    for name, pat, system, spec in _SPECIALTY_RULES:
        if re.search(pat, s):
            return out(system, "unknown", "specialty", name, spec)
    for name, pat, system, level in _GENERAL_RULES:
        if re.search(pat, s):
            if name.startswith("bankruptcy"):
                return out(system, level, "bankruptcy", name)
            base = "state" if system == "territorial" else system
            return out(system, level, f"{base}_{level}", name)
    if re.search(_SC_PATTERN, s):
        if state in SUPREME_IS_TRIAL:
            return out("state", "trial", "state_trial", "sc_supreme_is_trial")
        if state in SC_ALWAYS_APPELLATE:
            return out("state", "appellate", "state_appellate", "sc_pennsylvania")
        if state in SUPERIOR_COURT_STATES:
            return out("state", "unknown", "unknown", "ambiguous:SC_supreme_or_superior")
        return out("state", "appellate", "state_appellate", "sc_supreme")
    if re.search(_CC_PATTERN, s):
        if state in _CC_AMBIGUOUS_STATES:
            return out("state", "unknown", "unknown", "ambiguous:CC_commonwealth_or_common_pleas")
        return out("state", "trial", "state_trial", "cc_circuit_or_county")
    if state and re.fullmatch(rf"({_STATE_ALT}|{_TERR_ALT})", s):
        return out("state" if state not in TERRITORIES else "territorial", "unknown", "unknown",
                   "ambiguous:bare_state_name")
    return out("unknown", "unknown", "unknown", "unmatched")


# ---------------------------------------------------------------------------
# Per-decision overrides (config ``court_overrides``) and decision-header hints
# ---------------------------------------------------------------------------
VALID_SYSTEMS = {"federal", "state", "territorial", "tribal", "non_judicial", "unknown"}
VALID_LEVELS = {"trial", "appellate", "unknown"}
VALID_CATEGORIES = {"federal_trial", "federal_appellate", "state_trial", "state_appellate",
                    "bankruptcy", "specialty", "unknown"}


class OverrideError(ValueError):
    """A ``court_overrides`` entry in config is malformed."""


def validate_override(decision_id: str, ov: dict) -> None:
    """Raise OverrideError if an override entry is incomplete or uses unknown values."""
    need = ("court_system", "court_level", "court_category", "basis")
    missing = [k for k in need if not str(ov.get(k, "")).strip()]
    if missing:
        raise OverrideError(f"court_overrides[{decision_id!r}] is missing {missing}")
    if ov["court_system"] not in VALID_SYSTEMS:
        raise OverrideError(f"court_overrides[{decision_id!r}].court_system {ov['court_system']!r} not in {sorted(VALID_SYSTEMS)}")
    if ov["court_level"] not in VALID_LEVELS:
        raise OverrideError(f"court_overrides[{decision_id!r}].court_level {ov['court_level']!r} not in {sorted(VALID_LEVELS)}")
    if ov["court_category"] not in VALID_CATEGORIES:
        raise OverrideError(f"court_overrides[{decision_id!r}].court_category {ov['court_category']!r} not in {sorted(VALID_CATEGORIES)}")


def apply_override(cc: CourtClass, ov: dict | None) -> CourtClass:
    """Return ``cc`` with the override applied (rule becomes ``override:<basis>``)."""
    if not ov:
        return cc
    return CourtClass(cc.court_raw, ov["court_system"], ov["court_level"], ov["court_category"],
                      ov.get("specialty_type", cc.specialty_type) or "", ov.get("state", cc.state) or cc.state,
                      f"override:{ov['basis']}")


# Header patterns, searched in the first part of a decision's text. Used ONLY to
# propose a classification for manual review (results/court_level_unmatched.csv,
# column header_hint); never applied automatically.
_HEADER_RULES: list[tuple[str, str, str, str]] = [
    # (name, regex on upper-cased text, system, level)
    ("hdr_us_district", r"UNITED STATES DISTRICT COURT", "federal", "trial"),
    ("hdr_us_appeals", r"UNITED STATES COURT OF APPEALS", "federal", "appellate"),
    ("hdr_nj_app_div", r"SUPERIOR COURT OF NEW JERSEY\W+APPELLATE DIVISION", "state", "appellate"),
    ("hdr_ny_app_div", r"SUPREME COURT OF THE STATE OF NEW YORK\W+APPELLATE DIVISION|APPELLATE DIVISION",
     "state", "appellate"),
    ("hdr_pa_superior", r"SUPERIOR COURT OF PENNSYLVANIA", "state", "appellate"),
    ("hdr_superior", r"SUPERIOR\s+COURT", "state", "trial"),
    ("hdr_ny_supreme", r"SUPREME COURT OF THE STATE OF NEW YORK", "state", "trial"),
    ("hdr_supreme", r"SUPREME\s+COURT", "state", "appellate"),
    ("hdr_commonwealth", r"COMMONWEALTH COURT", "state", "appellate"),
    ("hdr_court_of_appeal", r"COURT\s+OF\s+APPEALS?|APPELLATE\s+COURT|APPEALS\s+COURT", "state", "appellate"),
    ("hdr_common_pleas", r"COURT OF COMMON PLEAS", "state", "trial"),
    ("hdr_pr_first_instance", r"TRIBUNAL DE PRIMERA INSTANCIA", "territorial", "trial"),
    ("hdr_pr_appeals", r"TRIBUNAL DE APELACIONES", "territorial", "appellate"),
    ("hdr_pr_supreme", r"TRIBUNAL SUPREMO", "territorial", "appellate"),
    ("hdr_trial_named", r"CIRCUIT COURT|CHANCERY COURT|COURT OF CHANCERY|DISTRICT COURT|COUNTY COURT|"
                        r"PROBATE COURT|FAMILY COURT|JUVENILE COURT|HOUSING COURT|LAND COURT|MUNICIPAL COURT",
     "state", "trial"),
]


def header_hint(text: str, max_chars: int = 2500) -> dict[str, str] | None:
    """Propose (system, level, rule, matched snippet) from a decision's opening text.

    The earliest-positioned match wins. Returns None if nothing matches. This is a
    REVIEW AID ONLY: a human confirms it and records an entry in ``court_overrides``.
    """
    head = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text or "")[:max_chars]).upper()
    best: tuple[int, str, str, str, str] | None = None
    for name, pat, system, level in _HEADER_RULES:
        m = re.search(pat, head)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), name, system, level, head[max(0, m.start() - 40): m.end() + 40])
    if best is None:
        return None
    return {"hint_rule": best[1], "hint_system": best[2], "hint_level": best[3], "hint_snippet": best[4].strip()}


UNMATCHED_COLUMNS = ["decision_id", "court_raw", "court_rule", "court_system", "state", "source_kind",
                     "n_rows_same_string", "text_extracted", "hint_rule", "hint_system", "hint_level",
                     "hint_snippet"]


def unmatched_table(frame: "pd.DataFrame", text_dir: "Path") -> "pd.DataFrame":
    """Frame decisions with court_category 'unknown', plus a header hint from the extracted text.

    Written by scripts/04_extract_text.py (after extraction), so the result does not depend on
    whether texts existed when the frame was built.
    """
    import pandas as pd

    unk = frame[frame["court_category"] == "unknown"].copy()
    per_string = unk.groupby("court_raw")["decision_id"].transform("size")
    rows = []
    for (_, r), n in zip(unk.iterrows(), per_string):
        rec = {"decision_id": r.decision_id, "court_raw": r.court_raw, "court_rule": r.court_rule,
               "court_system": r.court_system, "state": r.state, "source_kind": r.source_kind,
               "n_rows_same_string": int(n), "text_extracted": False,
               "hint_rule": "", "hint_system": "", "hint_level": "", "hint_snippet": ""}
        tp = text_dir / f"{r.decision_id}.txt"
        if tp.exists():
            rec["text_extracted"] = True
            hint = header_hint(tp.read_text(encoding="utf-8"))
            if hint:
                rec.update(hint)
        rows.append(rec)
    return pd.DataFrame(rows, columns=UNMATCHED_COLUMNS).sort_values(["court_raw", "decision_id"])
