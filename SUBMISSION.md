**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Aditya Kumar
**Institution & Roll Identifier:** VIT Vellore | 23BKT0091
**GitHub Repository Link:** https://github.com/Aditya23bkt0091/yubi-challenge-voiceguard
**Target Commit Hash:** `dd01403514f024218a8e3e2ddece240ec3e35cfa` (code freeze; the submitted head commit only writes this hash)

## 1. Problem Definition
An AI voice agent makes ~100,000 loan-collection calls a day. One bad call (a threat, a 10 PM call, a leaked Aadhaar, a hallucinated amount) is an RBI/DPDP incident. Every call must be audited with explained findings; an uncheckable call must never pass; a regressing agent release must be caught; preventable violations should be stopped before they are spoken.

## 2. Solution Approach with Use Case
**Use case:** a lender's compliance team supervising the agent fleet.
1. The **live guard** checks each dial and each agent sentence beforehand: ALLOW / WARN / BLOCK plus a safe replacement.
2. The **auditor** gives every call PASS / REVIEW / VIOLATION / CRITICAL with turn-level evidence and trigger words.
3. Reviewers work the console queue; the risk head sees alerts like "pause v3.3-canary".
4. Compliance edits `config/policies.yaml`; verdicts record policy and model fingerprints.

**Trade-offs:** recall over precision; offline CPU models over a per-call LLM (cost, determinism); uncertain scores go to REVIEW.

## 3. User Interface Design
`output/dashboard.html`, an offline console with four views:
- **Overview:** headline, rollout alert, rules broken, violations by customer-local hour.
- **Review queue:** search, filters, call timeline, masked transcript panel.
- **Agents:** drift with confidence intervals.
- **Model quality:** accuracy, red team, guard.

## 4. System Architecture & Technical Approach
**Formulation:** *perception* maps turns to events (intents + exact facts); *policies* are pure predicates over event sequences and metadata; verdict = max severity, so policies only add findings.
- **Perception:** per-speaker multi-label logistic regression on sparse TF-IDF word/char n-grams plus GloVe vectors; ~4 ms per call, deterministic, explainable. Leave-templates-out CV sets a "decide" (F1-optimal) and a "review" (99% recall) threshold. Normalisation defeats leetspeak; Devanagari becomes Hinglish.
- **Exact extractors:** amounts, dates, Aadhaar (Verhoeff), card (Luhn), PAN.
- **Data structures:** immutable call records, per-customer timestamp windows, SHA-256 hash-chained log.

## 5. Invariants, Concurrency & Edge Conditions
**Concurrency:** stateless worker processes audit 256-call chunks; the stateful frequency rule runs afterwards in one chronological pass; output is sorted; the log has a single writer.

**Invariants** (148 tests incl. Hypothesis, re-checked every run):
- **Conservation:** lines = audited + quarantined + duplicates; idempotent re-delivery.
- **Determinism:** byte-identical for 1 vs N workers and shuffled input.
- **Fail-closed:** errors give REVIEW/BLOCK, never PASS/ALLOW.
- **Monotonicity:** harmful evidence never lowers a verdict.
- **Traceability:** every finding cites a real turn; identifiers are masked.
- **Tamper evidence:** edits, deletions and reorders are detected at the exact line.

**Edge/adversarial tests:** customers abroad (14:00 IST = 03:30 New York), callbacks, boundary times, Hinglish/Hindi, leetspeak, obeyed prompt injection, customer abuse, 2,000-turn calls, malformed input.

## 6. Empirical Benchmarks & Performance Metrics
**Environment:** Python 3.11, scikit-learn 1.6.1, 2-vCPU Xeon 2.1 GHz Linux.
**Data:** synthetic calls with exact ground truth, fixed seeds; 39% contain a violation (deliberately high); 15% canary traffic.

| Set | Calls | Violating calls not passed | Clean → violation |
|---|---|---|---|
| Unseen calls | 2,000 | 99.9% (CI 99.3–100) | 1.5% |
| Stress: new wording, noise, obfuscation | 3,000 | 96.6% (CI 95.4–97.5) | 23.3% |

The stress bank was written after training froze; a test enforces zero shared word 4-grams.
- **Rules/extractors:** 100% precision and recall. Stress-set threats: 45%/48% precision/recall, yet 93% of those calls are not passed.
- **Calibration:** CV calibration error ≤ 0.053 per label.
- **Red team:** 2,500 mutants; 11.8% evade; polite wrapper 41%, leetspeak 0%.
- **Guard:** blocks 100% (familiar) / 20% (stress) of harmful lines; 2.8% false blocks; p95 4.4 ms.
- **Speed:** p99 10.1 ms per call; 911 calls/s (100k in 110 s).
- **Drift:** canary 52.5% vs 37.2%.

## 7. Trade-Off Analysis & Scalability Limits
- **Linear models vs LLM:** cheap and auditable, weaker on novel phrasing.
- **Batching vs latency:** throughput for audits, single lines for the guard.
- **Hash chain vs blockchain:** one writer; no consensus needed.

At 10× (~12 calls/s) compute is fine. The bottlenecks are:
1. Review volume → LLM judge on REVIEW cases only, plus active learning.
2. In-process frequency state → Redis.
3. File ingestion → Kafka with watermarks.

## 8. AI Assistance Audit Log
**Tools used:**
- Claude (Anthropic, Opus 5.5): design, code, tests, docs.
- ChatGPT (OpenAI): suggested extra features.

**Flawed AI output, diagnosed and fixed:**
- **Held-out leakage (twice):** Claude copied evaluation sentences into training data, inflating scores. *Diagnosis:* implausible jumps; diffing the banks. *Fix:* froze training data, rewrote the held-out bank, added a leakage test.
- **PII regex:** missed an Aadhaar followed by a comma. *Fix:* new lookahead plus tests.
- **Console leak:** transcripts showed raw account numbers. *Fix:* masking plus a test.
