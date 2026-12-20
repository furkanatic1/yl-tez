#!/usr/bin/env python3
"""Diagnostic for the oracle (equal-FA) threshold of explore_runs.py (exploratory; deviation log entry pending).

Why: false-alarm EVENTS (greedy 300 s refractory per host, classified by episode windows) are not monotone in the
threshold: lowering the threshold can merge or re-classify events, so the binary search in oracle_threshold() may stop
at a local boundary instead of the lowest threshold that still meets the budget.

What it does (scores are not modified): for each run it re-evaluates the stored oracle threshold and scans all
candidate thresholds in descending order. It reports
  lower      : the lowest threshold BELOW the stored one with FA/h <= B (searched over --window candidates, stopping after
               --patience consecutive violations), with its detection rate and RMST60
  viol_above : number of sampled thresholds ABOVE the stored one that violate the budget (non-monotonicity)
so the effect on the published oracle results can be quantified.
Usage: .venv/bin/python -u -I scripts/check_oracle.py 'cic*_main' --explore-dir explore3 --thr-file recal.json
Output: /data/results/<explore-dir>/oracle_check.csv
"""
import argparse
import glob
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
import explore_runs as X  # noqa: E402
from yltez.evaluate import alarm_hits, ttd_table  # noqa: E402
from yltez.episodes_hosts import episodes_with_hosts  # noqa: E402
from evaluate_runs import TEST_DAYS, test_hours  # noqa: E402


def outcome(sub, eps, thr):
    tt = ttd_table(eps, alarm_hits(sub, thr))
    if not len(tt):
        return np.nan, np.nan
    return float(tt["detected"].mean()), X.rmst60(tt["ttd"].to_numpy(float)) / 60


def check(rd, explore_dir, thr_file, budget, patience, window):
    cfg = json.loads((rd / "config.json").read_text())
    rep = json.loads((rd / "report.json").read_text())
    if thr_file:
        rep["thresholds"] = json.loads((rd / thr_file).read_text())["thresholds"]
    stored = json.loads((ROOT / "results" / explore_dir / f"{rd.name}.json").read_text())["oracle"]
    refr = float(cfg.get("refractory", 300.0))
    sc = pd.read_parquet(rd / "scores_test.parquet")
    sc = sc[np.isfinite(sc["score"])].reset_index(drop=True)
    eps = episodes_with_hosts(cfg["ds"], TEST_DAYS[(cfg["ds"], cfg["fold"])])
    hours = test_hours(sc)
    thr = float(rep["thresholds"][str(float(budget))])
    s = sc["score"].to_numpy()
    kth = np.partition(s, -min(X.TOPK, len(s)))[-min(X.TOPK, len(s))]
    sub = sc[s >= min(kth, thr)]

    def fa(t):
        _, k = X.false_events(sub, t, eps, refr)
        return np.isin(k, X.FA_KINDS).sum() / hours

    cand = np.unique(sub["score"].to_numpy())[::-1]          # descending
    t_b = float(stored["threshold"])
    ib = int(np.searchsorted(-cand, -t_b, side="left"))       # first candidate <= stored threshold
    # (1) lower thresholds than the stored one: lowest one with FA/h <= B before `patience` consecutive violations
    any_, bad = None, 0
    for t in cand[ib + 1: ib + 1 + window]:
        if fa(t) <= budget:
            any_, bad = t, 0
        else:
            bad += 1
            if bad >= patience:
                break
    # (2) higher thresholds than the stored one (sampled, at most `window` points): does any of them violate the budget?
    above = cand[:ib]
    idx = np.unique(np.linspace(0, len(above) - 1, min(window, len(above))).astype(int)) if len(above) else []
    viol_above = int(sum(fa(above[i]) > budget for i in idx))
    return cfg, stored, thr, hours, sub, eps, fa, any_, viol_above, len(above)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern", nargs="?", default="cic*_main")
    ap.add_argument("--explore-dir", default="explore3")
    ap.add_argument("--thr-file", default="recal.json")
    ap.add_argument("--budget", type=float, default=5.0)
    ap.add_argument("--patience", type=int, default=200)
    ap.add_argument("--window", type=int, default=2000)
    ap.add_argument("--fa-incl-ignore", action="store_true")
    a = ap.parse_args()
    if a.fa_incl_ignore:
        X.FA_KINDS = ("false", "ignore")
    runs = [pathlib.Path(p) for p in sorted(glob.glob(str(ROOT / "results/runs" / a.pattern)))]
    runs = [r for r in runs if (r / "scores_test.parquet").exists()
            and (ROOT / "results" / a.explore_dir / f"{r.name}.json").exists()]
    print(f"{len(runs)} runs", flush=True)
    rows = []
    for k, rd in enumerate(runs, 1):
        try:
            cfg, st, thr, hours, sub, eps, fa, any_, viol_above, n_above = check(
                rd, a.explore_dir, a.thr_file, a.budget, a.patience, a.window)
            t_b = float(st["threshold"])
            r = dict(run_id=rd.name, ds=cfg["ds"], sensor=cfg["sensor"], context=cfg["context"], det=cfg["det"], seed=cfg["seed"],
                     hours=hours, thr_binary=t_b, fa_binary=fa(t_b), fa_binary_stored=st["fa_per_hour"],
                     det_binary=st["det_rate"], rmst_binary=st["rmst60_min"], n_above=n_above, viol_above=viol_above)
            if any_ is None:
                r.update(thr_lower=np.nan, fa_lower=np.nan, det_lower=np.nan, rmst_lower=np.nan)
            else:
                d, rm = outcome(sub, eps, any_)
                r.update(thr_lower=float(any_), fa_lower=fa(any_), det_lower=d, rmst_lower=rm)
            rows.append(r)
            flag = "LOWER" if np.isfinite(r["thr_lower"]) else "ok   "
            print(f"{flag} [{k}/{len(runs)}] {rd.name} FA b={r['fa_binary']:.2f} lower={r['fa_lower']:.2f} viol_above={viol_above} "
                  f"det b={r['det_binary']} lower={r['det_lower']} RMST b={r['rmst_binary']} lower={r['rmst_lower']}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"ERR [{k}/{len(runs)}] {rd.name}: {e!r}", flush=True)
    df = pd.DataFrame(rows)
    out = ROOT / "results" / a.explore_dir / "oracle_check.csv"
    df.to_csv(out, index=False)
    if len(df):
        lo = df["thr_lower"].notna()
        print(f"stored FA/h reproduced: {np.allclose(df['fa_binary'], df['fa_binary_stored'])}")
        print(f"lower feasible threshold exists in {int(lo.sum())}/{len(df)} runs; budget violated above stored threshold "
              f"in {int((df['viol_above'] > 0).sum())} runs")
        if lo.any():
            print(f"  max |d det|={np.nanmax(np.abs(df.loc[lo, 'det_lower'] - df.loc[lo, 'det_binary'])):.3f}; "
                  f"max |d RMST60|={np.nanmax(np.abs(df.loc[lo, 'rmst_lower'] - df.loc[lo, 'rmst_binary'])):.2f} min")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
