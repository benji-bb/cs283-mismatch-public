# Rulebook

The coding rules for this project (D-041, D-044; clarified after validation30 in D-046). Human coders and the LLM labeller get **the same text**: everything from here down to the marker before section C is inserted word for word into the LLM's prompt. Sections C–E are for the human coders only (the Charlotin step, working rules, using the app).

You will read one court decision and answer the questions below about it.

**Example sentences** are invented for illustration. They are not quotes from real decisions.

**Three rules apply to every question:**
1. **Code what the court says.** Use only the court's own words, footnotes included.
   - A party's argument, or another court's observation, counts only if this court says it agrees ("As the State points out", "We agree"). Being "concerned" about it, or reporting it without comment, is not agreeing.
   - When the court says the lawyer **admitted or acknowledged** specific errors, the court is treating them as established, so they count for A ("In the reply brief, counsel acknowledged these errors, which included phantom cases"). Paste the sentence that describes the errors.
   - A parenthetical describing another case ("See *X* (sanctioning a lawyer who …)") is the other court's words, not this court's.
   - A heading ("Misrepresentation of Authority") is not evidence. Code the sentences under it.
2. **"Yes" needs a pasted sentence.** Copy one sentence word for word from the decision text: the whole sentence, or an unbroken part of it of at least four words. Don't shorten it with "..." or join pieces from different places. If you can't find a sentence that fits the rule, the answer is **No**.
3. **AI doesn't matter.** Code every question the same way whether the court finds AI was used, suspects it, or says nothing about it.

---

## 0. Scope

**S1. Exclude**: answer Yes only if the file is **not a court ruling that discusses errors in a lawyer's filing**. Examples: a lawyer's declaration or brief, a docket sheet, or a ruling that never mentions errors in a filing. Nothing else needs answering. Say why in Notes.

**S2. Derivative**: answer Yes if this is a **later ruling about an earlier AI sanction**, such as an appeal of the sanction, a fee dispute, or a motion to reconsider. Code what *this* ruling says, including errors and duties it recounts from the earlier ruling and agrees with. An order to show cause is not a sanction, so the ruling that follows it is not derivative. Neither is an appeal on the merits in which the appellate court finds errors in a brief filed with it.

If the ruling concerns several filers, code only the lawyer(s) the court criticises. If it criticises more than one, answer A and B across all of them together.

---

## A. Errors the court found (answer all three)

Only errors **in the lawyer's filing** count. The facts of the underlying lawsuit never do.

A covers errors in **cited authorities** (cases, statutes, rules) and **quotations from them**, nothing else. These are No for all three questions:
- false facts, made-up evidence, or mischaracterised opposing arguments ("There are no proposed findings." / "They make no such argument.");
- a real case cited with the wrong reporter, court or date;
- vague descriptions that name no authority or error type ("papers with AI-generated hallucinations and inaccuracies", "misstatements of law").

### A1. Fabricated: does the court say a cited authority does not exist?
**Yes** when the court says a case, statute or rule **does not exist, could not be found, or is fictitious** (also "phantom" or "hallucinated" cases).
- ✔ "The Court was unable to locate any decision called *Alpha v. Beta*, and the reporter citation leads to an unrelated case."
- ✔ "No such statute exists in the state's code."
- ✔ "This case does not appear to exist in any federal court." A hedged finding by the court counts.
- ✘ "The brief contains fabricated quotations." This is about quotations, so it is A3, not A1.
- ✘ "Counsel cited false legal authority." Too vague: it doesn't say the authority doesn't exist.

### A2. Misrepresented: does the court say a real authority does not support what it was cited for?
**Yes** when the court says a **real** case or statute **does not say, support or address** the point it was cited for.
- ✔ "*Gamma v. Delta* exists, but it concerns venue and says nothing about a carrier's duty of care."
- ✔ "The cited statute provides no such cause of action."
- ✘ "Counsel's brief contained misstatements of law." No authority is named or described.
- ✘ "The legal principles cited do not apply to resident defendants." Correct law that doesn't fit the facts is a weak argument, not a misrepresentation. A2 needs the authority not to say, hold or address what the filing claims it does.
- If the authority doesn't exist at all, that's A1, not A2.
- **Near-miss citations:** if the cited case doesn't exist as cited, but the court finds a real case with the same name and a near-identical citation and says it doesn't support the point, answer A1 **and** A2. If the citation leads to unrelated cases, answer A1 only.

### A3. False quote: does the court say quoted words are not in the source?
**Yes** when the court says **quoted language does not appear** in the source it was attributed to.
- ✔ "The quotation attributed to *Epsilon* appears nowhere in that opinion."
- ✔ "Counsel's brief included several hallucinated quotations from real cases."
- ✔ "Counsel cited several incorrect quotations." / "The brief misquotes *Zeta*." Incorrect, fabricated or misquoted quotations count, even when the court doesn't name the source, unless the court says they came from a case that doesn't exist.
- ✘ "*Epsilon* does not hold what counsel says it holds." This is about substance, not quoted words, so it is A2.
- ✘ A quote attributed to a case that doesn't exist. There is no real source for it to be missing from, so it is A1 only.
- ✘ A correct quote cited to the wrong page or paragraph.

A real case can have both a false quote and a misrepresented holding. Answer each question separately.

---

## B. Duty the court imposed on this lawyer

### B1. Duty: does the court say this lawyer should have, must, or failed to check their authorities, citations, quotations or filing?

A **duty sentence** has three parts:
- **an obligation or a failure:** must, should have, was required to, had a duty to, failed to, did not, took no steps to, could not be bothered to, without checking;
- **a checking act:** check, verify, confirm, read, review, or ensure / make sure that the authorities are real or accurate;
- **an object:** cases, authorities, citations, quotations, or the filing.

Its subject is the lawyer, either named or as "attorneys" in general. A general rule counts only if the court applies it to this lawyer ("Counsel did not do so").

- ✔ "Counsel had a duty to verify every citation before filing."
- ✔ "Attorneys must read the cases they cite. Counsel plainly did not."
- ✔ "At a minimum, counsel should have checked that the cases were real."
- ✔ "Going forward, counsel shall certify that each citation has been checked." A future duty counts, including one in a sanction the court only recommends, or one of several alternative sanctions.
- ✔ "Counsel should take care to ensure citations offered to the court are accurate."

These are **not duty sentences**. Each of them alone means B1 = No:
- ✘ Orders: "Counsel shall file a copy of each cited case by Friday." / "Show cause why sanctions should not issue."
- ✘ Descriptions of the errors or admissions: "Counsel admitted that four cases were miscited."
- ✘ Bare rule text: "Rule 11 requires a reasonable inquiry into the law." / "Rule 11 requires an attorney to conduct a reasonable inquiry into the basis for the legal arguments." / "an affirmative duty to investigate the legal underpinnings of a pleading." None says what to check.
- ✘ Briefing rules: "A brief must contain an argument with citations to the authorities." Including citations is not checking them.
- ✘ Failure to fix errors after notice: "Counsel failed to correct those misrepresentations."
- ✘ General standards with no checking act: "Submitting hallucinated citations is a divergence from the standards expected of attorneys." / "Counsel breached the duty of candor."
- ✘ Duties stated only in a parenthetical describing another case (general rule 1). A standard the court quotes in its own sentence still counts.
- ✘ Someone else's duty: an ALJ, the trial court, or a law firm that isn't sanctioned.
- ✘ Proposed or hypothetical rules: "The proposed rule would have required certification."
- ✘ Other courts' standards that this court doesn't apply: "Many courts now require AI certifications."

If B1 is **No**, you're done with B.

### B2. Read: does a duty sentence say to read the authority, or check that it supports the point?
**Yes** when a duty sentence asks the lawyer to **read** the authority or to confirm it **supports / stands for** the proposition.
- ✔ "Counsel was obligated to read each authority and confirm it stands for the proposition cited."
- ✔ "Rule 11 requires that attorneys read, and thereby confirm the existence and validity of, the legal authorities on which they rely." This standard formula is always B2 = Yes.
- ✔ "Counsel must ensure that the legal propositions and authority generated are trustworthy." A duty that names the legal propositions themselves counts.
- ✘ "Counsel should have checked the accuracy of the citations." "Accuracy" alone is not reading. The same goes for "review the case citations for accuracy", "ensure the citations were legitimate and factual" and "confirming the accuracy of cited caselaw".

### B3. Quotes: does a duty sentence mention checking quotations?
**Yes** only if a duty sentence itself mentions **quotations or quoted language**. If it does, B3 is Yes even when the sentence also lists other things to check, and even if the rest of it only says "accurate" or "real".
- ✔ "Counsel had to confirm that each quotation matched the source."
- ✔ "At a bare minimum: are these cases and quotations real?"
- ✔ "Counsel failed to ensure that the cases were real and that the case quotations were accurate."
- ✘ A duty to "check the brief for accuracy" in a case with false quotes. The errors don't create the duty.

**Search the whole decision** before answering B. Duties are often stated in several places: the Rule 11 discussion, the sanctions section, a "going forward" order. Search the text for `must`, `should have`, `failed to`, `duty`, `verify`, `read`, `check`, `confirm`. Answer B2 and B3 using **all** the duty sentences you find. For each "yes", paste the duty sentence that answers that question.

**The derived level** is shown on screen: none (B1 No) < check (B1 only) < read (B2) < quote (B3).

---

<!-- END OF SHARED INSTRUMENT: the LLM prompt includes everything above this line, and nothing below. -->

## C. Notes, flags and Step 2 (Charlotin)

- **Notes** are optional. The app adds the tags `[not_a_decision]`, `[derivative_decision]` and `[duty_implied_only]` for you.
- **Flag for discussion** when a rule didn't fit, and name the rule in Notes (e.g. "B1: unsure if quoted standard is applied to counsel"). When unsure, still give the answer the rule gives.
- **Step 2:** after saving Step 1, press **Reveal**. This **locks Step 1**. For each of fabricated / misrepresented / false quote:
  - **accept** Charlotin's value if the decision text is consistent with it under A1–A3;
  - **reject** it only if the text contradicts it, and paste the deciding sentence as the rationale.
- **Never change Step 1 to match Charlotin.** To fix a genuine reading mistake after Reveal, tick **Amend Step 1**, make the change, write a reason and press **Save amendment**. Your original blind answers are kept, and agreement uses them.

## D. Working rules for validation30

- Code each decision in one sitting, reading the whole text, footnotes included.
- **Blinding:**
  - Don't discuss any validation30 decision with the other coder until both submissions are exported.
  - Don't open `coding/local/` (yours or theirs), `llm_runs/`, `data/samples/*_strata.csv`, `*_allocation.csv`, `manifest*.json`, `results/sample_vs_frame.md`, `data/interim/frame.parquet` or `data/raw/charlotin/`. They reveal Charlotin's or the LLM's labels. The plain `data/samples/<set>.csv` files are safe.
  - Don't look decisions up on Charlotin's website.
- You may ask rule questions, but only in writing, in general terms, and shared with both coders (e.g. a GitHub issue) so both see the same answer. Don't edit this rulebook while coding.

## E. Using the app

- **Start** (from `pipeline/`): `make code CODER=aj SET=validation30` (Benji: `CODER=benji`). The browser opens at http://localhost:8501. If Streamlit asks for an email in the terminal, press Enter. To stop, close the tab and press `Ctrl+C`.
- **Screen:** the decision text is on the left, with keyword highlights and buttons to jump between hits and passages. You can add your own highlight terms. The questions are on the right, and the rulebook is at the bottom of the page.
- **Saving:**
  - Every save adds a line to `coding/local/<you>/<set>.jsonl`; nothing is overwritten.
  - **Prev / Next / Go to decision** autosave before moving.
  - **Skip** saves an unfinished decision as a draft marked `[skipped]`.
  - Closing the browser is safe: restarting reopens where you left off.
- **Export:** when every decision is `[done]`, open **Export submission** in the sidebar and press **Export**. This writes `coding/submissions/<you>_<set>.jsonl`, plus a `.sha256` checksum and an `.export.json` summary.
  - Push those three files **only after both of you have exported**.
  - "Force export" is an emergency backup only. The agreement script rejects incomplete submissions.
- **Troubleshooting:**

| You see | Do this |
|---|---|
| Reveal is greyed out | You changed Step 1 since saving: press **Save Step 1** first. |
| "Step 1 … is locked" | You already revealed Charlotin's labels; use **Amend Step 1** with a reason. |
| "Decision text not found" | Run `make fetch-samples` and `make extract`, then reload. Skip the decision meanwhile. |
| "Charlotin's value … is missing" | Don't code Step 2 for that decision; tell your partner (`make frame` may need re-running). |
| The page looks stuck | Reload the tab. Saved work is on disk. |
| Port already in use | Another copy of the app is running: close it. |
