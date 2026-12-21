#!/usr/bin/env python3
"""K77/K81: threshold integrity before evaluation. Every flow run must have recal.json with definition K73 and its own
run ID; every main run must have recal.json (window: K55 and K73 are identical, legacy file accepted) and, for main
runs, recal_h100.json with definition K73. Writes /data/results/threshold_manifest.csv (run, file, definition, sha256,
thresholds) and exits non-zero on any violation. Usage: .venv/bin/python -I scripts/check_thresholds.py"""
import hashlib
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
rows, bad = [], []
for rd in sorted((ROOT / "results/runs").iterdir()):
    if not (rd / "scores_test.parquet").exists() or not (rd / "config.json").exists():
        continue
    cfg = json.loads((rd / "config.json").read_text())
    flow, main = cfg.get("context") == "flow", rd.name.endswith("_main")
    need = (["recal.json"] if (flow or main) else []) + (["recal_h100.json"] if main else [])
    for f in need:
        p = rd / f
        if not p.exists():
            bad.append(f"{rd.name}: {f} missing")
            continue
        d = json.loads(p.read_text())
        if d.get("run_id") != rd.name:
            bad.append(f"{rd.name}: {f} run_id {d.get('run_id')}")
        defn = d.get("definition", "legacy")
        th = d.get("thresholds", {})
        if set(th) != {"1.0", "5.0", "20.0"} or not all(np.isfinite(float(x)) for x in th.values()):
            bad.append(f"{rd.name}: {f} thresholds {th}")
        if not (float(d.get("val_hours", 0)) > 0):  # K92: recal.json ve recal_h100.json
            bad.append(f"{rd.name}: {f} val_hours {d.get('val_hours')}")
        if (flow or f == "recal_h100.json") and defn != "K73":
            bad.append(f"{rd.name}: {f} definition {defn} (expected K73)")
        rows.append(dict(run_id=rd.name, context=cfg.get("context"), file=f, definition=defn,
                         sha256=hashlib.sha256(p.read_bytes()).hexdigest()[:16],
                         val_hours=d.get("val_hours"), **{f"thr_{k}": v for k, v in d.get("thresholds", {}).items()}))
pd.DataFrame(rows).to_csv(ROOT / "results/threshold_manifest.csv", index=False)
n_main = sum(1 for r in rows if r["run_id"].endswith("_main") and r["file"] == "recal.json")
by_ctx = {c: sum(1 for r in rows if r["run_id"].endswith("_main") and r["file"] == "recal.json" and r["context"] == c)
          for c in ("flow", "window")}
if by_ctx != {"flow": 72, "window": 102}:
    bad.append(f"main runs by context {by_ctx} != flow 72 / window 102")
print(f"threshold files: {len(rows)}; main runs with recal.json: {n_main}; violations: {len(bad)}")
for b in bad[:40]:
    print("  ", b)
if n_main != 174:
    bad.append(f"main runs with recal.json: {n_main} != 174")
sys.exit(1 if bad else 0)
