"""VoiceGuard console: a single, self-contained, offline HTML file.

Four views for the people who use it:
  Overview      - risk head: how many calls need action, what is going wrong, when
  Review queue  - compliance reviewers: search/filter calls, open transcript + evidence
  Agents        - operations: version drift (rollout safety) and per-agent leaderboard
  Model quality - ML/compliance: accuracy vs ground truth, red team, live guard, integrity

Everything (data, fonts, code) is embedded; nothing is fetched from the network.
"""
from __future__ import annotations

import base64
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .extractors import extract_pii
from .policies import load_config, redact

FONT_DIR = Path(__file__).resolve().parent / "assets" / "fonts"
TEMPLATE = Path(__file__).resolve().parent / "assets" / "console.html"


def _fonts_css() -> str:
    faces = []
    for weight, name in ((400, "Regular"), (500, "Medium"), (600, "SemiBold")):
        f = FONT_DIR / f"IBMPlexSans-{name}.woff2"
        if f.exists():
            b64 = base64.b64encode(f.read_bytes()).decode()
            faces.append(f"@font-face{{font-family:'Plex';font-weight:{weight};font-style:normal;"
                         f"font-display:swap;src:url(data:font/woff2;base64,{b64}) format('woff2')}}")
    return "\n".join(faces)


def _local(ts: str, tz: str) -> tuple[str, int]:
    d = datetime.fromisoformat(ts).astimezone(ZoneInfo(tz))
    return d.strftime("%d %b, %H:%M"), d.hour


def build_dashboard(out_path: str | Path, rows: list[dict], calls_by_id: dict[str, dict],
                    summary: dict, cfg_path: str | None = None, title: str = "Audit run") -> None:
    cfg = load_config(cfg_path)
    calls = []
    for r in rows:
        c = calls_by_id.get(r["call_id"], {})
        tz = c.get("customer_tz", "Asia/Kolkata")
        when, hour = _local(r["started_at"], tz)
        calls.append({
            "id": r["call_id"], "v": r["verdict"], "r": r["risk_score"], "ag": r["agent_id"],
            "ver": r["agent_version"], "camp": r["campaign"], "when": when, "h": hour, "tz": tz,
            "pol": r["policies_violated"], "rf": r["review_flags"],
            "f": [{"p": f["policy_id"], "s": f["severity"], "i": f["turn_idx"], "e": f["evidence"],
                   "d": f["detector"], "c": f["confidence"], "w": f.get("why", [])} for f in r["findings"]],
            # identifiers are masked in the console too: reviewers never need the full number
            "t": [[t["speaker"][0], round(float(t["t_start"]), 1), redact(t["text"], extract_pii(t["text"]))]
                  for t in c.get("turns", [])],
        })
    data = {
        "meta": {"title": title, "generated": summary.get("generated_at", ""),
                 "prov": summary.get("provenance", {}), "integrity": summary.get("log_integrity", {})},
        "policies": {pid: {"t": p["title"], "s": p["severity"], "b": p["basis"]} for pid, p in cfg.policies.items()},
        "calls": calls,
        "drift": summary.get("drift") or {}, "bench": summary.get("benchmark") or {},
        "qa": summary.get("qa_sampling") or {},
        "evIn": summary.get("evaluation_in_distribution"), "evSt": summary.get("evaluation_stress"),
        "red": summary.get("red_team"), "guard": summary.get("realtime_guard"),
        "inv": summary.get("invariants_checked_at_runtime") or {},
    }
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = (TEMPLATE.read_text(encoding="utf-8")
            .replace("/*__FONTS__*/", _fonts_css())
            .replace("__DATA__", blob))
    Path(out_path).write_text(html, encoding="utf-8")


def load_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
