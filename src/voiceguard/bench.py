"""Performance benchmarks: per-call latency (streaming path) and batch throughput."""
from __future__ import annotations

import os
import platform
import time

import numpy as np

from .datagen.generator import generate
from .engine import audit_calls
from .perception import PerceptionModels
from .pipeline import audit_all
from .policies import load_config
from .schema import parse_call

DAILY_TARGET = 100_000


def benchmark(model_path: str, n_latency: int = 300, n_throughput: int = 10_000,
              cfg_path: str | None = None, seed: int = 404) -> dict:
    cfg = load_config(cfg_path)
    models = PerceptionModels.load(model_path)
    raw, _ = generate(max(n_latency, n_throughput), seed, "heldout")
    calls = [parse_call(r) for r in raw]

    # 1. latency: one call at a time, exactly like the streaming path
    audit_calls(calls[:5], models, cfg)                       # warm-up
    lat = []
    for c in calls[:n_latency]:
        t0 = time.perf_counter()
        audit_calls([c], models, cfg)
        lat.append((time.perf_counter() - t0) * 1000)
    lat_arr = np.array(lat)

    # 2. throughput: batch path, 1 worker vs all cores
    results = {}
    cpu = os.cpu_count() or 1
    for workers in sorted({1, cpu}):
        t0 = time.perf_counter()
        audit_all(calls[:n_throughput], model_path, cfg, cfg_path, workers=workers,
                  models=models if workers == 1 else None)
        dt = time.perf_counter() - t0
        results[f"workers_{workers}"] = {"calls": n_throughput, "seconds": round(dt, 2),
                                         "calls_per_second": round(n_throughput / dt, 1)}
    best = max(r["calls_per_second"] for r in results.values())
    avg_turns = float(np.mean([len(c.turns) for c in calls[:n_latency]]))
    return {
        "environment": {"python": platform.python_version(), "machine": platform.machine(),
                        "cpu_count": cpu, "platform": platform.platform(terse=True)},
        "avg_turns_per_call": round(avg_turns, 1),
        "latency_ms": {"p50": round(float(np.percentile(lat_arr, 50)), 2),
                       "p95": round(float(np.percentile(lat_arr, 95)), 2),
                       "p99": round(float(np.percentile(lat_arr, 99)), 2),
                       "max": round(float(lat_arr.max()), 2), "n": n_latency},
        "throughput": results,
        "capacity": {
            "target_calls_per_day": DAILY_TARGET,
            "required_avg_calls_per_second": round(DAILY_TARGET / 86_400, 2),
            "calls_per_day_at_best_throughput": int(best * 86_400),
            "headroom_vs_target": f"{best * 86_400 / DAILY_TARGET:.0f}x",
            "seconds_to_audit_a_full_day": round(DAILY_TARGET / best, 1),
        },
    }
