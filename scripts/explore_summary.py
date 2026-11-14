#!/usr/bin/env python3
"""Keşifsel analiz özeti (explore_runs.py çıktıları; K53). Kullanım: .venv/bin/python -I scripts/explore_summary.py"""
import glob
import os
import sys
import pathlib

import pandas as pd

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
DIR = sys.argv[1] if len(sys.argv) > 1 else "explore"
X = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(ROOT / "results" / DIR / "explore_*.csv")))], ignore_index=True)
X = X.drop_duplicates("run_id")
X["cfg"] = X["sensor"].str[:2] + "|" + X["context"].str[:4] + "|" + X["det"]
print(f"{len(X)} koşu")
pd.set_option("display.width", 230)
pd.set_option("display.max_rows", 200)
X["kat"] = X["fold"]  # 2018: fold1 = Thu (1 Infiltration epizodu), fold2 = Fri (10 Bot epizodu) -> ayrı gösterilir
g = X.groupby(["kat", "cfg"])
cols = {"fa.fa_per_hour": "FA/sa", "fa.warm_share": "ısınma_payı", "fa.fa_per_hour_nowarm": "FA/sa_ısınmasız",
        "fa.collateral_share": "yan_etki_payı", "fa.top5_host_share": "ilk5_host_payı", "fa.hosts_with_false": "FA_host",
        "fa.exceed_ratio": "aşım_oranı_test/val", "cal.det_in_subject_warmup_share": "tespit_ısınmada",
        "cal.episodes_starting_in_warmup_share": "epizod_ısınmada"}
print("\n== X1: B=5 kalibre eşikte yanlış alarmların ayrıştırılması (tohum ortalaması) ==")
print(g[[c for c in cols if c in X]].mean().rename(columns=cols).round(2).to_string())
c2 = {"perm_cal.obs_det": "tespit", "perm_cal.perm_det_mean": "perm_tespit", "perm_cal.p_det": "p_tespit",
      "perm_cal.obs_rmst60_min": "RMST60", "perm_cal.perm_rmst60_mean_min": "perm_RMST60", "perm_cal.p_rmst": "p_RMST"}
print("\n== X2: host permütasyonu, kalibre eşik (p: medyan; küçük = alarmlar saldırı host'larında yoğun) ==")
t = g[[c for c in c2 if c in X]].agg({c: ("median" if c.endswith(("p_det", "p_rmst")) else "mean") for c in c2 if c in X})
print(t.rename(columns=c2).round(3).to_string())
c3 = {"oracle.fa_per_hour": "FA/sa", "oracle.det_rate": "tespit", "oracle.rmst60_min": "RMST60", "perm_oracle.perm_det_mean": "perm_tespit",
      "perm_oracle.p_det": "p_tespit", "perm_oracle.perm_rmst60_mean_min": "perm_RMST60", "perm_oracle.p_rmst": "p_RMST"}
print("\n== X3: kâhin eşik (testte gerçekleşen FA = 5/sa) + host permütasyonu ==")
t = g[[c for c in c3 if c in X]].agg({c: ("median" if c.endswith(("p_det", "p_rmst")) else "mean") for c in c3 if c in X})
print(t.rename(columns=c3).round(3).to_string())
