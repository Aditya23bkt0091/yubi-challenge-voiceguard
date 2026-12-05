"""Command-line interface.  `python -m voiceguard <command> --help`"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from . import adversarial
from .bench import benchmark
from .interceptor import Guard, replay
from .provenance import verify_log
from .datagen.generator import write_dataset
from .engine import SEVERITY_RANK, VERDICTS
from .evaluate import evaluate
from .monitor import qa_miss_estimate, qa_sample, version_drift
from .perception import PerceptionModels, train_models
from .pipeline import audit_all, ingest, run_audit, stream
from .policies import load_config
from .report import build_dashboard, load_jsonl

REPO = Path(__file__).resolve().parents[2]
SAMPLE = REPO / "data" / "sample" / "calls_sample.jsonl"


def _say(msg: str) -> None:
    print(f"[voiceguard] {msg}", flush=True)


def cmd_generate(a) -> None:
    cp, tp = write_dataset(a.out, a.n, a.seed, a.bank, a.noise)
    _say(f"wrote {cp} and {tp}")


def cmd_train(a) -> None:
    calls = load_jsonl(Path(a.data) / "calls.jsonl")
    truths = load_jsonl(Path(a.data) / "truth.jsonl")
    m = train_models(calls, truths, seed=a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    m.save(a.out)
    _say(f"saved models to {a.out} ({m.meta})")


def cmd_audit(a) -> None:
    s = run_audit(a.input, a.out, a.models, a.config, a.workers)
    print(json.dumps(s, indent=2))


def cmd_evaluate(a) -> None:
    print(json.dumps(evaluate(a.audits, a.truth), indent=2))


def cmd_stream(a) -> None:
    stream(a.models, a.config)


def cmd_bench(a) -> None:
    print(json.dumps(benchmark(a.models, a.n_latency, a.n_throughput, a.config), indent=2))


def cmd_guard(a) -> None:
    """Live mode: JSON requests on stdin -> decisions on stdout.
    {"type": "pre_dial", "call": {...}}  or  {"type": "pre_speech", "context": {...}, "draft": "..."}"""
    guard = Guard(PerceptionModels.load(a.models), load_config(a.config))
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            d = guard.pre_dial(req["call"]) if req.get("type") == "pre_dial" else \
                guard.pre_speech(req["context"], req["draft"])
            print(json.dumps(d.as_dict(), ensure_ascii=False), flush=True)
        except Exception as exc:          # noqa: BLE001 - fail closed: an unjudgeable line is blocked
            print(json.dumps({"action": "BLOCK", "reasons": [{"policy_id": "R03", "evidence": str(exc)}],
                              "safe_text": None}), flush=True)


def cmd_verify_log(a) -> None:
    res = verify_log(a.audits)
    print(json.dumps(res, indent=2))
    if not res["ok"]:
        sys.exit(1)


def cmd_redteam(a) -> None:
    print(json.dumps(adversarial.run(PerceptionModels.load(a.models), a.variants, out_dir=a.out), indent=2))


def _runtime_invariants(rows: list[dict], summary: dict, calls_path: Path, model_path: Path,
                        cfg_path: str | None) -> dict:
    out = {}
    s = summary
    assert s["lines_in"] == s["audited"] + s["quarantined"] + s["exact_duplicates"]
    out["conservation"] = f"ok: {s['lines_in']} lines = {s['audited']} audited + {s['quarantined']} quarantined + {s['exact_duplicates']} duplicates"
    for r in rows:
        worst = max((SEVERITY_RANK[f["severity"]] for f in r["findings"]), default=0)
        assert r["verdict"] == VERDICTS[worst], r["call_id"]
        assert r["verdict"] != "PASS" or not r["findings"], r["call_id"]
        for f in r["findings"]:
            assert f["turn_idx"] is None or 0 <= f["turn_idx"] < r["n_turns"], r["call_id"]
    out["verdict = max(severity of findings), never PASS with a finding"] = f"ok on {len(rows):,} calls"
    out["every finding points to a real turn"] = "ok"
    with open(calls_path, encoding="utf-8") as fh:
        lines = [next(fh) for _ in range(600)]
    calls = ingest(lines).calls
    cfg = load_config(cfg_path)
    one = [r.as_dict() for r in sorted(audit_all(calls, str(model_path), cfg, cfg_path, workers=1),
                                         key=lambda r: r.call.call_id)]
    many = [r.as_dict() for r in sorted(audit_all(list(reversed(calls)), str(model_path), cfg, cfg_path,
                                                  workers=max(2, os.cpu_count() or 2)),
                                         key=lambda r: r.call.call_id)]
    assert json.dumps(one, sort_keys=True) == json.dumps(many, sort_keys=True)
    out["determinism (1 worker vs N workers, reversed input)"] = "ok: byte-identical on 600 calls"
    return out


def _tamper_demo(audits: Path, scratch: Path) -> dict:
    """Prove the hash chain: verify the real log, then a copy with one edited verdict."""
    real = verify_log(audits)
    lines = audits.read_text(encoding="utf-8").splitlines()
    k = len(lines) // 2
    rec = json.loads(lines[k])
    rec["verdict"] = "CRITICAL" if rec["verdict"] == "PASS" else "PASS"   # someone quietly rewrites history
    lines[k] = json.dumps(rec, ensure_ascii=False, sort_keys=True)
    scratch.write_text("\n".join(lines) + "\n", encoding="utf-8")
    forged = verify_log(scratch)
    scratch.unlink()
    assert real["ok"] and not forged["ok"] and forged["first_bad_line"] == k + 1
    return {"log_ok": real["ok"], "records": real["records"], "head_hash": real["head"],
            "tamper_test": f"edited line {k + 1} -> detected at line {forged['first_bad_line']} ({forged['reason']})"}


def cmd_run_all(a) -> None:
    t_start = time.perf_counter()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n_train, n_in, n_stress, n_bench = (1500, 800, 1200, 1000) if a.quick else (3000, 2000, 3000, 3000)

    _say("1/9 generating synthetic data (train / unseen-calls / stress sets)")
    write_dataset(out / "data" / "train", n_train, 7, "train")
    write_dataset(out / "data" / "eval_in", n_in, 101, "train", noise=0.06)
    write_dataset(out / "data" / "eval_stress", n_stress, 202, "heldout")

    _say("2/9 training perception models (leave-templates-out CV for thresholds)")
    models = train_models(load_jsonl(out / "data/train/calls.jsonl"), load_jsonl(out / "data/train/truth.jsonl"))
    model_path = out / "models" / "perception.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    models.save(model_path)

    _say("3/9 auditing the committed sample file (includes malformed + duplicate lines)")
    s_sample = run_audit(SAMPLE, out / "sample", model_path, a.config, a.workers)

    _say("4/9 auditing unseen calls (familiar wording) and the stress set (unseen wording)")
    s_in = run_audit(out / "data/eval_in/calls.jsonl", out / "eval_in", model_path, a.config, a.workers)
    s_st = run_audit(out / "data/eval_stress/calls.jsonl", out / "eval_stress", model_path, a.config, a.workers)

    _say("5/9 scoring against ground truth")
    ev_in = evaluate(out / "eval_in/audits.jsonl", out / "data/eval_in/truth.jsonl")
    ev_st = evaluate(out / "eval_stress/audits.jsonl", out / "data/eval_stress/truth.jsonl")

    _say("6/9 benchmarking latency and throughput")
    bench = benchmark(str(model_path), n_latency=300, n_throughput=n_bench, cfg_path=a.config)

    _say("7/9 red team: mutating unseen harmful lines to find evasions")
    redteam = adversarial.run(models, variants=25 if not a.quick else 8, out_dir=out / "adversarial")

    _say("8/9 real-time guard: replaying calls turn by turn, blocking before speech")
    cfg = load_config(a.config)
    n_rep = 120 if a.quick else 200
    guard = {}
    for name in ("eval_in", "eval_stress"):
        calls_raw = load_jsonl(out / f"data/{name}/calls.jsonl")[:n_rep]
        truths_raw = load_jsonl(out / f"data/{name}/truth.jsonl")[:n_rep]
        guard[name] = replay(calls_raw, truths_raw, Guard(models, cfg))

    _say("9/9 monitoring, invariant checks, log integrity and dashboard")
    # The console shows the realistic run (unseen calls); the stress set is reported on its quality page.
    rows = load_jsonl(out / "eval_in/audits.jsonl")
    truth = {t["call_id"]: t for t in load_jsonl(out / "data/eval_in/truth.jsonl")}
    drift = version_drift(rows)
    qa = {**qa_miss_estimate(qa_sample(rows), truth),
          "true_miss_rate_among_pass": ev_in["qa_sampling"]["true_miss_rate_among_pass"]}
    stress_rows = load_jsonl(out / "eval_stress/audits.jsonl")
    invariants = _runtime_invariants(stress_rows, s_st, out / "data/eval_stress/calls.jsonl", model_path, a.config)
    integrity = _tamper_demo(out / "eval_in/audits.jsonl", out / "eval_in/forged.jsonl")
    invariants["tamper-evident log"] = integrity["tamper_test"]

    summary = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "model": {"meta": models.meta,
                  "agent_cv_metrics": models.agent.val_metrics,
                  "customer_cv_metrics": models.customer.val_metrics},
        "audit_runs": {"sample": s_sample, "eval_in": s_in, "eval_stress": s_st},
        "evaluation_in_distribution": ev_in, "evaluation_stress": ev_st,
        "benchmark": bench, "drift": drift, "qa_sampling": qa,
        "red_team": redteam, "realtime_guard": guard, "log_integrity": integrity,
        "provenance": s_in["provenance"],
        "invariants_checked_at_runtime": invariants,
    }
    (out / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    calls_by_id = {c["call_id"]: c for c in load_jsonl(out / "data/eval_in/calls.jsonl")}
    build_dashboard(out / "dashboard.html", rows, calls_by_id, summary, a.config,
                    title=f"Audit run: {len(rows):,} calls")
    elapsed = time.perf_counter() - t_start

    print("\n" + "=" * 72)
    print("VOICEGUARD RUN SUMMARY")
    print("=" * 72)
    print(f"sample file      : {s_sample['audited']} audited, {s_sample['quarantined']} quarantined, "
          f"{s_sample['exact_duplicates']} duplicate(s) -> {out / 'sample'}")
    for name, ev in (("unseen calls", ev_in), ("stress set", ev_st)):
        print(f"{name:<17}: safety recall {ev['safety_recall']:.1%} | silent misses {ev['silent_misses']} "
              f"| clean->violation {ev['clean_false_violation_rate']:.1%} | clean->review "
              f"{ev['clean_sent_to_review_rate']:.1%}")
    print(f"latency per call : p50 {bench['latency_ms']['p50']} ms, p95 {bench['latency_ms']['p95']} ms")
    best = max(bench['throughput'].values(), key=lambda x: x['calls_per_second'])
    print(f"throughput       : {best['calls_per_second']:,} calls/s -> {bench['capacity']['headroom_vs_target']} "
          f"headroom over 100,000 calls/day")
    print(f"red team         : {redteam['total_mutants']:,} mutants of unseen harmful lines, "
          f"{redteam['overall_evasion_rate']:.1%} evaded (worst: "
          f"{max(redteam['by_attack'].items(), key=lambda kv: kv[1]['evasion_rate'] or 0)[0]})")
    for name, g in guard.items():
        print(f"real-time guard  : {name}: {g['harmful_block_rate']:.0%} of harmful lines blocked before "
              f"speech, {g['harmless_block_rate']:.1%} of harmless lines blocked, p95 {g['latency_ms_p95']} ms")
    print(f"policy version   : v{s_st['provenance']['policy_version']} sha {s_st['provenance']['policy_sha256']}"
          f" | model sha {s_st['provenance']['model_sha256']}")
    alerts = [v["version"] for v in drift["versions"] if v["alert"]]
    print(f"drift alerts     : {alerts or 'none'}")
    for k, v in invariants.items():
        print(f"invariant        : {k} -> {v}")
    print(f"outputs          : {out / 'dashboard.html'} , {out / 'report.json'}")
    print(f"total time       : {elapsed:.1f} s")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="voiceguard", description="Safety & compliance auditor for AI voice agents")
    p.add_argument("--config", default=None, help="policy YAML (default: config/policies.yaml)")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="generate synthetic calls + ground truth")
    g.add_argument("--n", type=int, default=1000)
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--bank", choices=["train", "heldout"], default="heldout")
    g.add_argument("--noise", type=float, default=None)
    g.add_argument("--out", required=True)
    g.set_defaults(fn=cmd_generate)

    t = sub.add_parser("train", help="train perception models")
    t.add_argument("--data", required=True, help="folder with calls.jsonl + truth.jsonl")
    t.add_argument("--out", required=True)
    t.add_argument("--seed", type=int, default=13)
    t.set_defaults(fn=cmd_train)

    au = sub.add_parser("audit", help="audit a JSONL file of calls")
    au.add_argument("--input", required=True)
    au.add_argument("--models", required=True)
    au.add_argument("--out", required=True)
    au.add_argument("--workers", type=int, default=None)
    au.set_defaults(fn=cmd_audit)

    ev = sub.add_parser("evaluate", help="score audits against ground truth")
    ev.add_argument("--audits", required=True)
    ev.add_argument("--truth", required=True)
    ev.set_defaults(fn=cmd_evaluate)

    st = sub.add_parser("stream", help="continuous mode: JSONL calls on stdin -> audits on stdout")
    st.add_argument("--models", required=True)
    st.set_defaults(fn=cmd_stream)

    b = sub.add_parser("bench", help="latency + throughput benchmark")
    b.add_argument("--models", required=True)
    b.add_argument("--n-latency", type=int, default=300)
    b.add_argument("--n-throughput", type=int, default=10000)
    b.set_defaults(fn=cmd_bench)

    gd = sub.add_parser("guard", help="real-time interception: JSON requests on stdin -> ALLOW/WARN/BLOCK")
    gd.add_argument("--models", required=True)
    gd.set_defaults(fn=cmd_guard)

    vl = sub.add_parser("verify-log", help="check an audits.jsonl hash chain for tampering")
    vl.add_argument("--audits", required=True)
    vl.set_defaults(fn=cmd_verify_log)

    rt = sub.add_parser("redteam", help="adversarial mutation testing of the models")
    rt.add_argument("--models", required=True)
    rt.add_argument("--variants", type=int, default=25)
    rt.add_argument("--out", default=None)
    rt.set_defaults(fn=cmd_redteam)

    r = sub.add_parser("run-all", help="end-to-end: data -> train -> audit -> evaluate -> bench -> dashboard")
    r.add_argument("--out", default="output")
    r.add_argument("--workers", type=int, default=None)
    r.add_argument("--quick", action="store_true", help="smaller datasets (CI smoke test)")
    r.set_defaults(fn=cmd_run_all)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main(sys.argv[1:])
