# One target per pipeline step. Run `make help` for the list.
# Variables: CODER=aj|benji  SET=practice|pilot20|validation30|flagged_review|validation_topup<k>
# D-042: gate and gold on validation30 (+ top-ups); pilot20 is calibration only.
#            RUN=<llm run id(s)>  K=<top-up batch>  APPROVE=<approved USD for a paid LLM step>
PY      := .venv/bin/python
SET     ?= practice
CODER   ?=
RUN     ?=
APPROVE ?=
K       ?=
# Paid LLM steps load .env into the environment of that one command (values never echoed).
LOADENV := set -a; [ -f .env ] && . ./.env; set +a;

.PHONY: help setup snapshot frame fetch-samples fetch-all extract passages samples \
        samples-validation30 track-samples code agreement reconcile llm-estimate llm-validate llm-evidence \
        llm-gate llm-full llm-topup llm-extra flag-review analysis figures test reproduce lock

help:
	@echo "Setup:      make setup"
	@echo "Data:       make snapshot | frame | fetch-samples | fetch-all | extract | passages | samples | samples-validation30 | track-samples"
	@echo "Coding:     make code CODER=aj SET=practice | pilot20 | validation30"
	@echo "Agreement:  make agreement SET=pilot20        (calibration report: the failed pilot; not gold)"
	@echo "            make agreement SET=validation30   (the gate: validation30 + every validation_topup<k>)"
	@echo "            make reconcile SET=validation30   (gold set: validation30 + every validation_topup<k>)"
	@echo "            D-042: gate and gold on validation30 (+ top-ups); pilot20 is calibration only"
	@echo "LLM:        make llm-estimate SET=validation30"
	@echo "            make llm-validate SET=validation30 APPROVE=1.00 (paid; only after BOTH validation30 exports)"
	@echo "            make llm-evidence RUN=<id> [APPROVE=..]"
	@echo "            make llm-gate RUN=\"<validation30 run id> [<topup run ids>]\""
	@echo "            make llm-topup K=1 APPROVE=0.50        (paid; only after both top-up exports)"
	@echo "            make llm-extra SET=pilot20 APPROVE=1.00  (paid; non-gold hand-coded set, D-051)"
	@echo "            make llm-full APPROVE=15.00            (paid; only after the gate passes)"
	@echo "            make flag-review RUN=<id>"
	@echo "Analysis:   make analysis"
	@echo "Figures:    make figures                  (paper figures -> ../paper/figures, from stored results)"
	@echo "Checks:     make test | make reproduce"

setup:
	python3.11 -m venv .venv
	$(PY) -m pip install pip==26.3      # pinned (repro audit m8)
	$(PY) -m pip install -r requirements.lock
	@test -f .env || cp .env.example .env
	@echo "Setup done. Add ANTHROPIC_API_KEY to .env yourself (never paste it into chat)."

lock:
	.venv/bin/pip-compile --strip-extras --output-file requirements.lock requirements.in

# ---- data (spec 3) ---------------------------------------------------------
snapshot:
	@$(LOADENV) $(PY) scripts/01_snapshot_charlotin.py

frame:
	$(PY) scripts/02_build_frame.py

# Fetch texts for the sample candidate pool first, then everything else.
# Sampling needs the readable frame (>=300 decisions), so the sample pool is the whole frame.
fetch-samples:
	@$(LOADENV) $(PY) scripts/03_fetch_texts.py --yes

fetch-all:
	@$(LOADENV) $(PY) scripts/03_fetch_texts.py --yes

extract:
	$(PY) scripts/04_extract_text.py

passages:
	$(PY) scripts/05_extract_passages.py

samples:
	$(PY) scripts/06_draw_samples.py

# D-038: validation30 = stratified 30-decision subsample of validation50 (validation50 files unchanged).
samples-validation30:
	$(PY) scripts/06_draw_samples.py --validation30

# Commit extracted text + passages for every sampled decision only (D-003).
track-samples:
	@for f in data/samples/*.csv; do case "$$f" in *_strata.csv|*_allocation.csv) continue;; esac; \
	  tail -n +2 "$$f" | cut -d, -f1; done | sort -u | while read i; do \
	  git add -f data/interim/text/$$i.txt data/interim/text/$$i.norm.txt data/interim/text/$$i.pages.json data/interim/passages/$$i.json; done
	@echo "Staged text and passages for all sampled decisions. Review with git status, then commit."

# ---- hand-coding (spec 5) --------------------------------------------------
code:
	@test -n "$(CODER)" || (echo "Usage: make code CODER=aj SET=practice   (CODER is missing)"; exit 2)
	@case "$(origin SET)" in "command line"|environment) ;; *) \
	  echo "Usage: make code CODER=aj SET=practice   (SET is missing: name the set explicitly: practice, pilot20, validation30, flagged_review or validation_topup<k>)"; exit 2;; esac
	@test -n "$(SET)" || (echo "Usage: make code CODER=aj SET=practice   (SET is empty)"; exit 2)
	.venv/bin/streamlit run app/coding_app.py --server.address 127.0.0.1 \
	  --browser.gatherUsageStats false -- --coder $(CODER) --set $(SET)

# ---- agreement and reconciliation (spec 6) ---------------------------------
# SET=validation30 always includes every validation_topup<k> (D-011c; D-042).
agreement:
	$(PY) scripts/08_agreement.py --set $(SET)

# D-049/D-052: gold Variable A (and B) is the coders' agreed reading, for validation30 and flagged_review.
reconcile:
	$(PY) scripts/09_reconcile.py --set $(SET) --a-by-discussion --a-by-discussion-decision D-049

# ---- LLM (spec 7). Paid targets refuse to run without APPROVE=<usd>. -------
llm-estimate:
	@case "$(origin SET)" in "command line"|environment) ;; *) echo "Usage: make llm-estimate SET=validation30|validation_topup<k>|full"; exit 2;; esac
	$(PY) scripts/10_llm_label.py --set $(SET) --estimate-cost

llm-validate:
	@case "$(SET)" in validation30) ;; *) echo "Usage: make llm-validate SET=validation30 APPROVE=<usd>   (top-ups: make llm-topup)"; exit 2;; esac
	@test -n "$(APPROVE)" || (echo "Paid step. Run 'make llm-estimate SET=$(SET)' first, then: make llm-validate SET=$(SET) APPROVE=<usd>"; exit 2)
	@$(LOADENV) $(PY) scripts/10_llm_label.py --set $(SET) --approve-cost $(APPROVE)

# D-051: label a hand-coded but non-gold set (pilot20, practice) with the gate-tested prompt, so it enters the analysis.
llm-extra:
	@case "$(SET)" in pilot20|practice) ;; *) echo "Usage: make llm-extra SET=pilot20|practice APPROVE=<usd>"; exit 2;; esac
	@test -n "$(APPROVE)" || (echo "Paid step. Run 'make llm-estimate SET=$(SET)' first, then: make llm-extra SET=$(SET) APPROVE=<usd>"; exit 2)
	@$(LOADENV) $(PY) scripts/10_llm_label.py --set $(SET) --approve-cost $(APPROVE)

llm-topup:
	@test -n "$(K)" -a -n "$(APPROVE)" || (echo "Paid step. Run 'make llm-estimate SET=validation_topup<k>' first, then: make llm-topup K=<k> APPROVE=<usd>"; exit 2)
	@$(LOADENV) $(PY) scripts/10_llm_label.py --set validation_topup$(K) --approve-cost $(APPROVE)

llm-evidence:
	@test -n "$(RUN)" || (echo "Usage: make llm-evidence RUN=<run id> [APPROVE=<usd> for re-queue]"; exit 2)
	@$(LOADENV) $(PY) scripts/11_check_evidence.py --run $(RUN) $(if $(APPROVE),--approve-cost $(APPROVE),)

llm-gate:
	@test -n "$(RUN)" || (echo "Usage: make llm-gate RUN=\"<validation30 run id> [<topup run ids>]\""; exit 2)
	$(PY) scripts/12_llm_vs_gold.py $(foreach r,$(RUN),--run $(r))

llm-full:
	@test -n "$(APPROVE)" || (echo "Paid step. Run 'make llm-estimate SET=full' first, then: make llm-full APPROVE=<usd>"; exit 2)
	@$(LOADENV) $(PY) scripts/10_llm_label.py --set full --batch --approve-cost $(APPROVE)
	@echo "Next: make llm-evidence RUN=<the full run id printed above>"

flag-review:
	@test -n "$(RUN)" || (echo "Usage: make flag-review RUN=<full run id>"; exit 2)
	$(PY) scripts/13_flag_for_review.py $(foreach r,$(RUN),--run $(r))

# ---- analysis (spec 8) -----------------------------------------------------
analysis:
	$(PY) scripts/14_analysis.py --stretch

# Publication figures (PNG 300 dpi + PDF) from the stored results; nothing is re-estimated.
figures:
	$(PY) scripts/15_figures.py

# ---- checks ----------------------------------------------------------------
test:
	$(PY) -m pytest -q

# Everything downstream of the pinned snapshot, offline, from cached raw data.
reproduce:
	$(PY) scripts/02_build_frame.py
	$(PY) scripts/04_extract_text.py
	$(PY) scripts/05_extract_passages.py
	$(PY) scripts/06_draw_samples.py
	$(PY) scripts/06_draw_samples.py --validation30
	@echo "Reproduce done. Compare data/samples/*.csv and manifests with the committed copies (git diff)."

