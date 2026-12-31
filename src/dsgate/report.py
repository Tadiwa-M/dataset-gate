"""Write the gate's verdict as report.json (for machines / the agent) and report.html (for people)."""
from __future__ import annotations

import html
import json
import time
from pathlib import Path

from .core import Result

COLORS = {"PASS": "ok", "WARN": "warn", "FAIL": "bad", "SKIP": "muted"}


def verdict(results: list[Result], fail_on_warn: bool = False) -> str:
    if any(r.status == "FAIL" for r in results):
        return "BLOCKED"
    if fail_on_warn and any(r.status == "WARN" for r in results):
        return "BLOCKED"
    return "PASSED"


def write(results: list[Result], out_dir: Path, dataset: str, v: str,
          rule_notes: list[str] | None = None) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    data = {"dataset": dataset, "verdict": v, "time": stamp, "rules_applied": rule_notes or [],
            "results": [{"check": r.check, "status": r.status, "summary": r.summary,
                         "details": r.details, "artifacts": r.artifacts} for r in results]}
    jp = out_dir / "report.json"
    jp.write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
    rows = []
    for r in results:
        arts = "".join(f'<div><img src="{html.escape(Path(a).name)}" alt="" loading="lazy"></div>'
                       for a in r.artifacts if a.lower().endswith((".jpg", ".png")))
        det = html.escape(json.dumps(r.details, indent=1, default=str))
        rows.append(f"""<section><h2><span class="st" style="color:var(--{COLORS[r.status]})">{r.status.capitalize()}</span>
{html.escape(r.check)}</h2><p>{html.escape(r.summary)}</p>{arts}
<details><summary>details</summary><pre>{det}</pre></details></section>""")
    hp = out_dir / "report.html"
    hp.write_text(f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Dataset Gate Report</title><style>
:root{{--bg:#fff;--fg:#1a1c1f;--muted:#62676f;--line:#dfe1e4;--ok:#1d7044;--warn:#8a5a00;--bad:#b42318}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#16181b;--fg:#e4e6e9;--muted:#9a9fa8;--line:#2c2f34;--ok:#6fbf8f;--warn:#d9a94a;--bad:#f0857b}}}}
:root[data-theme="dark"]{{--bg:#16181b;--fg:#e4e6e9;--muted:#9a9fa8;--line:#2c2f34;--ok:#6fbf8f;--warn:#d9a94a;--bad:#f0857b}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif}}
main{{max-width:960px;margin:0 auto;padding:24px 16px}} h1{{margin:0 0 4px;font-size:22px}}
section{{border-top:1px solid var(--line);padding:12px 0}} h2{{font-size:16px;margin:0 0 4px}}
.st{{font-size:13px;margin-right:8px}}
.big{{font-size:28px;font-weight:700;color:{'var(--bad)' if v == 'BLOCKED' else 'var(--ok)'}}}
img{{max-width:100%;margin:6px 0}}
pre{{font-size:12px;overflow-x:auto}} .m{{color:var(--muted)}}
</style></head><body><main><h1>Dataset gate report</h1>
<p class="m">{html.escape(dataset)}, {stamp}</p><p class="big">{v}</p>
{''.join(f'<p class="m">Your rule applied: {html.escape(n)}</p>' for n in rule_notes or [])}
{''.join(rows)}</main></body></html>""", encoding="utf-8")
    return jp, hp
