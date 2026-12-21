#!/usr/bin/env python3
"""Exploratory diagnostic (K71): is the later detection of the LSTM autoencoder explained by sequence warm-up?

The LSTM needs L=30 consecutive windows of a host before it emits a score; earlier windows are NaN and are dropped
before evaluation, whereas the dense AE scores every window. Two checks on the stored scores (no retraining):
  1. warm-up exposure: share of episodes whose subject host has no LSTM score yet at the episode start t0
  2. common support: the dense AE (same thresholds, recal.json) is re-evaluated only on the windows that the LSTM also
     scores (same day, host, time). If the LSTM - AE gap persists on common support, the delay is not a warm-up artefact.
TTD = first threshold exceedance in the contact area (primary definition, K43/K46); per-episode median over seeds;
RMST60 pooled over the test episodes of each sensor, as in the primary H2b test.
Usage: .venv/bin/python -u -I scripts/check_common_support.py [--budget 5]
Output: /data/results/stats3/common_support_{episodes,summary}.csv
"""
import argparse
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
from yltez.evaluate import alarm_hits, ttd_table  # noqa: E402
from yltez.episodes_hosts import episodes_with_hosts  # noqa: E402
from evaluate_runs import TEST_DAYS  # noqa: E402

SPECS = (("cic2017", "f17"), ("cic2018", "fold1"), ("cic2018", "fold2"))
SEEDS = (11, 23, 37, 41, 53)
KEY = ["day", "h1", "t"]


def load(rid):
    rd = ROOT / "results/runs" / rid
    sc = pd.read_parquet(rd / "scores_test.parquet")
    return rd, sc


def thr_of(rd, budget):
    return float(json.loads((rd / "recal.json").read_text())["thresholds"][str(float(budget))])


def ttd(eps, sc, thr):
    t = ttd_table(eps, alarm_hits(sc, thr))
    return t.set_index("ep_id")["ttd"].where(t.set_index("ep_id")["detected"], np.inf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=5.0)
    a = ap.parse_args()
    rows, win = [], []
    for ds, fold in SPECS:
        eps = episodes_with_hosts(ds, TEST_DAYS[(ds, fold)])
        for sensor in ("zeek", "nfstream"):
            _, ls11 = load(f"{ds}_{fold}_{sensor}_W300L30_lstm_s11_main")
            sup = ls11.loc[np.isfinite(ls11["score"]), KEY].drop_duplicates()
            first = sup.groupby(["day", "h1"])["t"].min()
            warm = np.array([first.get((d, h), np.inf) > t0 for d, h, t0 in zip(eps["day"], eps["subject"], eps["t0"])])
            per = {}
            for seed in SEEDS:
                rl, sl = load(f"{ds}_{fold}_{sensor}_W300L30_lstm_s{seed}_main")
                ra, sa = load(f"{ds}_{fold}_{sensor}_W300_ae_s{seed}_main")
                sl = sl[np.isfinite(sl["score"])]
                sa = sa[np.isfinite(sa["score"])]
                sa_c = sa.merge(sup, on=KEY, how="inner")
                per[seed] = dict(lstm=ttd(eps, sl, thr_of(rl, a.budget)), ae=ttd(eps, sa, thr_of(ra, a.budget)),
                                 ae_common=ttd(eps, sa_c, thr_of(ra, a.budget)), ae_kept=len(sa_c) / max(1, len(sa)),
                                 n_ae=len(sa), n_ae_common=len(sa_c))
            for i, e in enumerate(eps["ep_id"]):
                r = dict(ds=ds, fold=fold, sensor=sensor, ep_id=e, subject_in_lstm_warmup=bool(warm[i]))
                for k in ("lstm", "ae", "ae_common"):
                    r[f"ttd_{k}"] = float(np.median([per[s][k].get(e, np.inf) for s in SEEDS]))
                r["ae_rows_kept"] = float(np.mean([per[s]["ae_kept"] for s in SEEDS]))
                rows.append(r)
            win.append(dict(sensor=sensor, n_ae=sum(per[s]["n_ae"] for s in SEEDS), n_ae_common=sum(per[s]["n_ae_common"] for s in SEEDS)))
            print(f"{ds} {fold} {sensor}: {len(eps)} episodes, {int(warm.sum())} start in LSTM warm-up", flush=True)
    E = pd.DataFrame(rows)
    out = ROOT / "results/stats3"
    out.mkdir(parents=True, exist_ok=True)
    E.to_csv(out / "common_support_episodes.csv", index=False)
    W = pd.DataFrame(win)
    S = []
    for sensor, g in E.groupby("sensor"):
        rm = {k: float(np.minimum(g[f"ttd_{k}"], 3600).mean() / 60) for k in ("lstm", "ae", "ae_common")}
        S.append(dict(sensor=sensor, episodes=len(g), in_warmup=int(g["subject_in_lstm_warmup"].sum()),
                      rmst60_lstm=rm["lstm"], rmst60_ae=rm["ae"], rmst60_ae_common=rm["ae_common"],
                      gap_full=rm["lstm"] - rm["ae"], gap_common=rm["lstm"] - rm["ae_common"],
                      ae_rows_kept_episode_weighted=float(g["ae_rows_kept"].mean()),
                      ae_windows_kept=float(W.loc[W["sensor"] == sensor, "n_ae_common"].sum() / W.loc[W["sensor"] == sensor, "n_ae"].sum())))
    S = pd.DataFrame(S)
    S.to_csv(out / "common_support_summary.csv", index=False)
    print(S.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
