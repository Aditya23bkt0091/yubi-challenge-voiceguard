# Problem 4 – AI Voice Agent Safety & Invariant Verification

**Candidate Name:** Aditya Kumar
**Institution & Roll Identifier:** VIT Vellore | 23BKT0091
**GitHub Repository Link:** https://github.com/Aditya23bkt0091/yubi-challenge-voiceguard
**Target Commit Hash:** the SHA given to the coordinator (the commit that adds this line). Code frozen at `8079a07ead766233d54dfd3e0b226f5ece0619c4`; the final commit only records this hash.

## 1. Problem Definition
An AI voice agent makes ~100,000 loan calls a day. One bad call (a threat, a 10 PM call, a leaked Aadhaar, a hallucinated amount) is a regulatory incident. The auditor must check every call, explain each finding, never pass a call it could not check, catch a bad agent release early, and ideally stop violations before they are spoken.

## 2. Solution Approach
1. **Live guard** checks each dial and each agent line *before* it happens: ALLOW / WARN / BLOCK plus a safe replacement line.
2. **Auditor** gives every call PASS / REVIEW / VIOLATION / CRITICAL with turn-level evidence and the words that triggered it.
3. Compliance edits `config/policies.yaml`; every verdict is stamped with policy and model fingerprints.

**Trade-offs:** recall over precision; offline CPU models over a per-call LLM; uncertain scores go to REVIEW.

## 3. User Interface
`output/dashboard.html`: an offline console with four views.
- **Overview:** headline, rollout alert, rules broken, violations by customer-local hour.
- **Review queue:** search, filters, side panel with transcript, call timeline and masked identifiers.
- **Agents:** version drift with confidence intervals, agent ranking.
- **Model quality:** accuracy, red team, live guard, guarantees.

## 4. System Architecture & Technical Approach
**Formulation:** perception maps turns to events; policies are pure predicates over event sequences and metadata; verdict = worst severity, so policies only add findings.
- **Perception:** per-speaker logistic regression on word/char n-grams plus GloVe vectors. Normalisation defeats leetspeak and spaced letters; Devanagari is transliterated to Hinglish. Leave-templates-out cross-validation sets "decide" and 99%-recall "review" thresholds.
- **Exact extractors:** ₹/lakh amounts, dates, Aadhaar (Verhoeff), card (Luhn), PAN.
- **Audit log:** SHA-256 hash chain.

## 5. Invariants, Concurrency & Edge Conditions
Tested (147 tests incl. Hypothesis) and re-checked at runtime:
- **Conservation:** lines = audited + quarantined + duplicates; idempotent re-delivery.
- **Determinism:** byte-identical for 1 vs N workers and shuffled input.
- **Fail-closed:** errors give REVIEW (auditor) or BLOCK (guard), never PASS/ALLOW.
- **Monotonicity:** harmful evidence never lowers a verdict.
- **Rule supremacy & traceability:** every finding cites a real turn; identifiers are masked in logs and UI.
- **Tamper evidence:** any edit, deletion, insertion or reordering is detected at the exact line.

**Edge cases:** customers abroad (14:00 IST = 03:30 New York), callbacks, Hinglish/Hindi, obeyed prompt injection, customer abuse not blamed on agent, 2,000-turn calls, malformed input.

## 6. Empirical Benchmarks
Python 3.11, 2-core VM, fixed seeds.

| Set | Calls | Violating calls not passed | Clean → violation |
|---|---|---|---|
| Unseen calls | 2,000 | 99.9% (CI 99.3–100) | 1.5% |
| Stress: unseen wording, noise, obfuscation | 3,000 | 96.6% (CI 95.4–97.5) | 23.3% |

The stress bank was written after training froze (a test enforces zero shared word 4-grams).
- **Rules/extractors:** 100% precision and recall on both sets. Model rules weaken on novel wording (threats 45%/48% precision/recall), yet ≥93% of those calls are not passed.
- **Red team:** 2,500 mutants; 11.8% evade. Leetspeak, spacing and capitals evade 0%; the polite wrapper evades 41% (the top retraining target).
- **Live guard:** blocks 100% of harmful lines (familiar wording) and 20% (stress) before speech; 2.8% false blocks; p95 5 ms.
- **Speed:** 1,009 calls/s (100k calls in 99 s); 4 ms per call.
- **Drift:** canary build flagged at 52.5% vs 37.2%, driven by P07, P09 and P10.

## 7. Trade-Off Analysis & Scalability Limits
- **Linear models vs LLM:** fast, auditable and cheap, but weaker on novel phrasing (quantified above).
- **Hash chain vs blockchain:** one writer, many verifiers; no consensus needed.

At 10× (1M calls/day) compute is fine. The bottlenecks are:
1. Review volume → LLM judge only on REVIEW/model-only findings, plus active learning from reviewer labels and red-team evasions.
2. The in-memory frequency tracker → Redis keyed by customer.
3. File ingestion → Kafka with watermarks.

Audio (tone, speech-to-text, telephony) is future work.

## 8. AI Assistance Audit Log
**Tool used:** Claude (Anthropic) for design, code, tests and docs. All numbers come from running the code.
- **Held-out leakage (twice):** the AI added near-copies of evaluation sentences to training data. *Fix:* froze training data, rewrote the held-out bank, added a 4-gram leakage test.
- **PII regex:** `(?![\d,])` missed an Aadhaar followed by a comma. *Fix:* `(?!\d)(?![,.]\d)` plus tests.
- **Console leak:** transcripts showed raw account numbers. *Fix:* masking plus a test.
