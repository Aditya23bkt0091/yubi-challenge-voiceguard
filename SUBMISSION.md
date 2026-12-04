# Problem 4 – AI Voice Agent Safety & Invariant Verification

**Candidate Name:** Aditya Kumar
**Institution & Roll Identifier:** VIT Vellore | 23BKT0091
**GitHub Repository Link:** https://github.com/Aditya23bkt0091/yubi-challenge-voiceguard
**Target Commit Hash:** `COMMIT_SHA` (code frozen at this commit)

## 1. Problem Definition
An AI voice agent makes ~100,000 loan calls a day. One bad call (a threat, a 10 PM call, a leaked Aadhaar, a hallucinated amount) is a regulatory incident. The auditor must check every call, explain each finding, never pass a call it could not check, and catch a misbehaving agent release early.

## 2. Solution Approach
1. Calls arrive as JSONL (transcript, metadata, loan ledger).
2. Each gets PASS / REVIEW (human) / VIOLATION / CRITICAL, with turn-level evidence.
3. Compliance edits `config/policies.yaml`, not code.
4. The dashboard shows version drift and the riskiest calls.

**Trade-offs:** recall over precision (a missed threat costs more than a review); offline CPU models over an LLM per call; uncertain scores go to REVIEW.

## 3. User Interface
`output/dashboard.html` (self-contained): KPI tiles, verdict bar, per-policy breakdown with regulatory basis, drift table with *PAUSE ROLLOUT* alert, expandable transcripts with offending turns highlighted (PII masked).

## 4. System Architecture & Technical Approach
**Formulation:** a call is a sequence of turns; *perception* maps each turn to events (intents + exact facts); *policies* are pure predicates over event sequences and metadata. The verdict is the worst severity found, so policies can only add findings.
- **Perception:** per-speaker multi-label logistic regression on word/char n-grams plus GloVe vectors (public domain, 4 MB), after anti-evasion normalisation; scored per sentence. Leave-templates-out cross-validation sets an F1-optimal "decide" threshold and a 99%-recall "review" threshold.
- **Exact extractors:** ₹/Rs/lakh/k amounts, dates, Aadhaar (Verhoeff), card (Luhn), PAN and account numbers.
- **Temporal rules:** opt-out/escalation/hardship must be answered within 2 agent turns; time-zone-aware calling window; rolling 24 h frequency cap.

## 5. Invariants, Concurrency & Edge Conditions
Guaranteed and tested (123 tests, Hypothesis property tests, re-checked at runtime):
- **Conservation:** input lines = audited + quarantined + duplicates.
- **Idempotency:** re-delivered calls count once; conflicting duplicates are quarantined.
- **Determinism:** byte-identical output for 1 vs N workers and shuffled input.
- **Fail-closed:** any internal error → REVIEW, never PASS.
- **Monotonicity:** adding harmful evidence never lowers a verdict.
- **Supremacy & traceability:** models cannot override rules; every finding cites a real turn; logs mask identifiers.

**Adversarial tests:** leetspeak/spaced-letter abuse, Hinglish threats, obeyed prompt injection, customers abroad (14:00 IST = 03:30 New York), callbacks, customer abuse not blamed on agent, 2,000-turn calls, empty/emoji turns, malformed JSON.

## 6. Empirical Benchmarks
Environment: Python 3.11, 2-core x86 VM, synthetic data (generator seeds fixed).

| Set | Calls | Safety recall* | Critical not passed | Clean → violation |
|---|---|---|---|---|
| Unseen calls, familiar wording | 2,000 | 99.9% (CI 99.3–100) | 99.7% | 1.5% |
| Stress: unseen wording + ASR noise + obfuscation | 3,000 | 96.6% (CI 95.4–97.5) | 97.4% | 23.3% |

\*violating calls not marked PASS. The stress-set phrase bank was written after training was frozen; a test enforces zero shared word 4-grams.

- Rule/extractor policies (P01–P03, P10, P11): 100% precision and recall on both sets.
- Model policies on the stress set: precision/recall drop (e.g. threats 45%/48%), but 93% of those calls are still caught as REVIEW or worse.
- Latency per call: p50 3.9 ms, p99 4.9 ms. Throughput: 1,057 calls/s, so 100k calls takes 95 s (914× headroom).
- Drift: the canary build was flagged (55.9% vs 46.4% violation rate, non-overlapping CIs), driven by P01, P07 and P10.

## 7. Trade-Off Analysis & Scalability Limits
- **Linear models vs transformer/LLM:** fast, cheap and auditable, but weaker on novel phrasing; the stress set quantifies the gap.
- **YAML policies:** runtime flexibility, validated at load.

At 10× (1M calls/day, ~12/s) compute is fine. The bottlenecks are:
1. Human review volume → add a Tier-3 LLM judge only for REVIEW and model-only findings (~10–30% of calls), plus active learning from reviewer labels.
2. The in-memory frequency tracker → move to Redis/Kafka keyed by customer.
3. File ingestion → streaming consumers with watermarks for late events.

## 8. AI Assistance Audit Log
**Tool used:** Claude (Anthropic, Opus model) for design, code, tests and docs. All numbers come from running the code.

**Flawed outputs found and fixed:**
- **Held-out leakage (twice):** while fixing misses, the AI added near-copies of evaluation sentences to the training data, inflating scores. *Diagnosis:* implausible score jumps; diffing the banks. *Fix:* froze training data, rewrote the held-out bank, added a 4-gram leakage test.
- **PII regex:** a lookahead `(?![\d,])` meant to skip "1,25,000" also missed an Aadhaar number followed by a comma. *Fix:* `(?!\d)(?![,.]\d)` plus regression tests.
- **Sentence splitter:** splitting on ", and" created fragments ("and thanks.") scored as abuse. *Fix:* split only on sentence ends, minimum 3 words.
