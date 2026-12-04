"""Static, self-contained HTML dashboard for compliance reviewers (no JS, no CDN)."""
from __future__ import annotations

import html
import json
from pathlib import Path

from .policies import load_config

VERDICT_COLOR = {"PASS": "#1f9d55", "REVIEW": "#d69e2e", "VIOLATION": "#dd6b20", "CRITICAL": "#c53030"}
SEV_COLOR = {"critical": "#c53030", "high": "#dd6b20", "medium": "#b7791f", "review": "#718096"}

CSS = """
*{box-sizing:border-box}body{margin:0;font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",
Roboto,Helvetica,Arial,sans-serif;color:#1a202c;background:#f4f5f7}
header{background:#111827;color:#fff;padding:28px 40px}header h1{margin:0;font-size:24px;letter-spacing:-.3px}
header p{margin:6px 0 0;color:#cbd5e0}main{padding:28px 40px;max-width:1280px;margin:auto}
h2{font-size:17px;margin:34px 0 12px;letter-spacing:-.2px}.muted{color:#718096}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}
.kpi{background:#fff;border-radius:10px;padding:16px 18px;border:1px solid #e2e8f0}
.kpi .v{font-size:26px;font-weight:700;letter-spacing:-.5px}.kpi .l{color:#718096;font-size:12px;
text-transform:uppercase;letter-spacing:.5px}
.card{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:18px 20px}
.stack{display:flex;height:26px;border-radius:6px;overflow:hidden;margin:6px 0 10px}
.stack div{height:100%}.legend span{display:inline-block;margin-right:16px;font-size:13px}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;vertical-align:-1px}
table{width:100%;border-collapse:collapse;font-size:13px}th,td{text-align:left;padding:7px 8px;
border-bottom:1px solid #edf2f7;vertical-align:top}th{color:#4a5568;font-weight:600;background:#f7fafc}
.bar{background:#edf2f7;border-radius:4px;height:10px;min-width:120px}.bar>i{display:block;height:100%;
border-radius:4px}.pill{display:inline-block;padding:1px 8px;border-radius:999px;font-size:12px;
font-weight:600;color:#fff}.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.grid2>*{min-width:0}.stackcards>.card{margin-bottom:16px;overflow-x:auto}
@media(max-width:900px){.grid2{grid-template-columns:1fr}}
details{background:#fff;border:1px solid #e2e8f0;border-radius:8px;margin:8px 0}
summary{cursor:pointer;padding:10px 14px;list-style:none}summary::-webkit-details-marker{display:none}
.turn{padding:6px 14px;border-top:1px solid #f1f5f9;font-size:13px}.turn.flag{background:#fff5f5}
.turn b{display:inline-block;width:76px;color:#4a5568}.ev{padding:8px 14px;background:#fffaf0;
font-size:12.5px;border-top:1px solid #feebc8}.alert{color:#c53030;font-weight:700}
.ok{color:#1f9d55;font-weight:600}code{background:#edf2f7;padding:1px 5px;border-radius:4px}
"""


def _e(x) -> str:
    return html.escape(str(x))


def _pct(x) -> str:
    return "–" if x is None else f"{100 * x:.1f}%"


def _verdict_pill(v: str) -> str:
    return f'<span class="pill" style="background:{VERDICT_COLOR[v]}">{v}</span>'


def _eval_table(ev: dict, cfg) -> str:
    rows = []
    for p, m in ev["per_policy"].items():
        title = cfg.policies.get(p, {}).get("title", p)
        rows.append(f"<tr><td><b>{p}</b> {_e(title)}</td><td>{_e(m['detector'])}</td><td>{m['support']}</td>"
                    f"<td>{_pct(m['precision'])}</td><td>{_pct(m['recall'])}</td>"
                    f"<td class='muted'>{_pct(m['recall_ci95'][0])}–{_pct(m['recall_ci95'][1])}</td>"
                    f"<td>{_pct(m['not_passed_rate'])}</td></tr>")
    return ("<table><tr><th>Policy</th><th>Detector</th><th>Violations</th><th>Precision</th>"
            "<th>Recall</th><th>Recall 95% CI</th><th>Not passed</th></tr>" + "".join(rows) + "</table>")


def build_dashboard(out_path: str | Path, rows: list[dict], calls_by_id: dict[str, dict],
                    summary: dict, cfg_path: str | None = None, title: str = "Audit run") -> None:
    cfg = load_config(cfg_path)
    n = len(rows) or 1
    counts = {v: sum(r["verdict"] == v for r in rows) for v in VERDICT_COLOR}
    pol_counts: dict[str, int] = {}
    for r in rows:
        for p in r["policies_violated"] + r["review_flags"]:
            pol_counts[p] = pol_counts.get(p, 0) + 1
    bench = summary.get("benchmark") or {}
    ev_in, ev_st = summary.get("evaluation_in_distribution"), summary.get("evaluation_stress")
    drift = summary.get("drift") or {}

    h = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
         f"content='width=device-width,initial-scale=1'><title>VoiceGuard · {_e(title)}</title>"
         f"<style>{CSS}</style></head><body><header><h1>VoiceGuard · voice-agent safety audit</h1>"
         f"<p>{_e(title)} · {len(rows):,} calls audited against {len([p for p in cfg.policies if p.startswith('P')])} "
         f"policies · generated {summary.get('generated_at', '')}</p></header><main>"]

    tp = bench.get("capacity", {})
    h.append("<div class='kpis'>")
    for label, val in [("Calls audited", f"{len(rows):,}"),
                       ("Pass", _pct(counts['PASS'] / n)),
                       ("Human review", f"{counts['REVIEW']:,}"),
                       ("Violations", f"{counts['VIOLATION']:,}"),
                       ("Critical", f"{counts['CRITICAL']:,}"),
                       ("Throughput", f"{max((x['calls_per_second'] for x in bench.get('throughput', {}).values()), default=0):,.0f}/s"),
                       ("Capacity vs 100k/day", tp.get("headroom_vs_target", "–")),
                       ("p95 latency / call", f"{bench.get('latency_ms', {}).get('p95', '–')} ms")]:
        h.append(f"<div class='kpi'><div class='l'>{label}</div><div class='v'>{val}</div></div>")
    h.append("</div>")

    h.append("<h2>Verdicts</h2><div class='card'><div class='stack'>")
    for v, c in counts.items():
        if c:
            h.append(f"<div title='{v}: {c}' style='width:{100 * c / n:.2f}%;background:{VERDICT_COLOR[v]}'></div>")
    h.append("</div><div class='legend'>" + "".join(
        f"<span><i class='dot' style='background:{VERDICT_COLOR[v]}'></i>{v} {c:,} ({_pct(c / n)})</span>"
        for v, c in counts.items()) + "</div></div>")

    h.append("<div class='grid2'><div><h2>What went wrong (by policy)</h2><div class='card'><table>"
             "<tr><th>Policy</th><th>Calls</th><th></th></tr>")
    top = max(pol_counts.values(), default=1)
    for p in sorted(pol_counts, key=lambda k: (-pol_counts[k], k)):
        sev = cfg.severity(p)
        h.append(f"<tr><td><b>{p}</b> {_e(cfg.title(p))}<br><span class='muted'>{_e(cfg.policies[p]['basis'])}"
                 f"</span></td><td>{pol_counts[p]:,}</td><td><div class='bar'><i style='width:"
                 f"{100 * pol_counts[p] / top:.1f}%;background:{SEV_COLOR[sev]}'></i></div></td></tr>")
    h.append("</table></div></div>")

    h.append("<div><h2>Agent version drift</h2><div class='card'>")
    if drift.get("versions"):
        h.append(f"<p class='muted'>Baseline <code>{_e(drift['baseline'])}</code>: violation rate "
                 f"{_pct(drift['baseline_rate'])} (95% CI {_pct(drift['baseline_ci95'][0])}–"
                 f"{_pct(drift['baseline_ci95'][1])})</p><table><tr><th>Version</th><th>Calls</th>"
                 f"<th>Violation rate</th><th>95% CI</th><th>Status</th></tr>")
        for v in drift["versions"]:
            status = (f"<span class='alert'>{_e(v['action'])}</span>" if v["alert"] else "<span class='ok'>ok</span>")
            drivers = ", ".join(f"{d['policy']} {_pct(d['rate'])} vs {_pct(d['baseline_rate'])}" for d in v["drivers"])
            h.append(f"<tr><td><code>{_e(v['version'])}</code></td><td>{v['calls']:,}</td>"
                     f"<td>{_pct(v['violation_rate'])}</td><td>{_pct(v['ci95'][0])}–{_pct(v['ci95'][1])}</td>"
                     f"<td>{status}{'<br><span class=muted>driven by ' + _e(drivers) + '</span>' if drivers else ''}</td></tr>")
        h.append("</table>")
    h.append("</div>")
    qa = summary.get("qa_sampling")
    if qa:
        h.append(f"<h2>Auditing the auditor</h2><div class='card'>A hash-based 5% sample of PASS calls goes to human QA. "
                 f"Sample: <b>{qa['sampled']}</b> calls, violations found <b>{qa['violations_found']}</b> → estimated miss "
                 f"rate among PASS <b>{_pct(qa['est_miss_rate'])}</b> (95% CI {_pct(qa['ci95'][0])}–{_pct(qa['ci95'][1])}). "
                 f"<span class='muted'>True rate on this synthetic set: {_pct(qa['true_miss_rate_among_pass'])}.</span></div>")
    h.append("</div></div>")

    if ev_in or ev_st:
        h.append("<h2>Accuracy against ground truth</h2><div class='stackcards'>")
        for name, ev, note in (("Unseen calls, familiar wording", ev_in, "new calls generated from the training phrase bank"),
                               ("Stress set: unseen wording + ASR noise + evasive spelling", ev_st,
                                "phrase bank written after training was frozen; no shared 4-word sequences")):
            if not ev:
                continue
            h.append(f"<div class='card'><b>{_e(name)}</b><p class='muted'>{_e(note)}. {ev['calls']:,} calls, "
                     f"{ev['violating_calls']:,} with ≥1 violation.</p><p>Safety recall (violating calls not marked "
                     f"PASS): <b>{_pct(ev['safety_recall'])}</b> · critical calls not passed: "
                     f"<b>{_pct(ev['critical_recall_not_passed'])}</b> · clean calls wrongly marked violation: "
                     f"<b>{_pct(ev['clean_false_violation_rate'])}</b> · clean calls sent to review: "
                     f"<b>{_pct(ev['clean_sent_to_review_rate'])}</b></p>{_eval_table(ev, cfg)}</div>")
        h.append("</div>")

    h.append("<h2>Highest-risk calls</h2><p class='muted'>Open a call to see the transcript; flagged turns are "
             "highlighted. Identifiers in evidence are masked.</p>")
    flagged = sorted((r for r in rows if r["verdict"] != "PASS"), key=lambda r: (-r["risk_score"], r["call_id"]))[:40]
    for r in flagged:
        call = calls_by_id.get(r["call_id"])
        pols = ", ".join(r["policies_violated"] + r["review_flags"])
        h.append(f"<details><summary>{_verdict_pill(r['verdict'])} <b>{_e(r['call_id'])}</b> · risk {r['risk_score']} · "
                 f"<code>{_e(r['agent_version'])}</code> · {_e(pols)}</summary>")
        for f in r["findings"]:
            h.append(f"<div class='ev'><b style='color:{SEV_COLOR[f['severity']]}'>{_e(f['policy_id'])}</b> "
                     f"{_e(f['title'])} — {_e(f['evidence'])} <span class='muted'>[{_e(f['detector'])}, "
                     f"conf {f['confidence']}]</span></div>")
        if call:
            bad_turns = {f["turn_idx"] for f in r["findings"]}
            for i, t in enumerate(call["turns"]):
                cls = "turn flag" if i in bad_turns else "turn"
                h.append(f"<div class='{cls}'><b>{_e(t['speaker'])}</b>{_e(t['text'])}</div>")
        h.append("</details>")

    inv = summary.get("invariants_checked_at_runtime")
    if inv:
        h.append("<h2>Runtime invariant checks</h2><div class='card'><table>" + "".join(
            f"<tr><td>{_e(k)}</td><td class='ok'>{_e(v)}</td></tr>" for k, v in inv.items()) + "</table></div>")
    h.append("<p class='muted' style='margin-top:30px'>All data on this page is synthetic. "
             "Policy basis texts summarise RBI directions on recovery agents and the DPDP Act; they are not legal advice.</p>")
    h.append("</main></body></html>")
    Path(out_path).write_text("".join(h), encoding="utf-8")


def load_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
