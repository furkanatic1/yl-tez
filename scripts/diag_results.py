#!/usr/bin/env python3
"""Betimsel tanı tabloları (F7; hipotez testi değil): bütçe sapması, veri seti ve aile bazında tespit, şans düzeyi.

  T1: veri seti × yapılandırma: testte gerçekleşen FA/saat (B=1/5/20; tohum ortalaması) ve B'ye oranı
  T2: veri seti × yapılandırma (B=5): tespit oranı, şans tespit oranı (dairesel kaydırma), PR-AUC
  T3: saldırı ailesi × yapılandırma (B=5): tespit oranı (tohum medyanı TTD ile) ve medyan TTD (dk)
Kullanım: .venv/bin/python -I scripts/diag_results.py [--arm main]
Çıktı: /data/results/stats/diag_T{1,2,3}.csv + ekrana özet.
"""
import argparse
import glob
import os
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="main")
    ap.add_argument("--eval-dir", default="eval")
    ap.add_argument("--out", default="stats")
    a = ap.parse_args()
    od = ROOT / "results" / a.out
    od.mkdir(parents=True, exist_ok=True)
    S = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(ROOT / "results" / a.eval_dir / "summary_*.csv")))], ignore_index=True)
    S = S[S["run_id"].str.endswith("_main") & (S["arm"] == a.arm)]
    S["cfg"] = S["sensor"].str[:2] + "|" + S["context"].str[:4] + "|" + S["det"]
    n_runs = S.groupby(["ds", "cfg"])["run_id"].nunique()
    print(f"koşu sayısı (veri seti × yapılandırma): min {n_runs.min()}, maks {n_runs.max()}; toplam {S['run_id'].nunique()}")
    T1 = S.pivot_table(index=["ds", "cfg"], columns="budget", values="fa_per_hour", aggfunc="mean").round(1)
    T1.columns = [f"FA@B{int(c)}" for c in T1.columns]
    T1["oran@B5"] = (T1["FA@B5"] / 5).round(1)
    T1.to_csv(od / "diag_T1.csv")
    s5 = S[S["budget"] == 5.0]
    T2 = s5.groupby(["ds", "cfg"]).agg(det=("det_rate", "mean"), chance=("chance_det_rate", "mean"),
                                       pr_auc=("pr_auc", "mean"), n_ep=("n_episodes", "first")).round(3)
    T2["det−chance"] = (T2["det"] - T2["chance"]).round(3)
    T2.to_csv(od / "diag_T2.csv")
    rows = []
    for r in s5.drop_duplicates("run_id").itertuples():
        t = pd.read_parquet(ROOT / "results" / a.eval_dir / f"ttd_{r.run_id}.parquet")
        t = t[(t["arm"] == a.arm) & (t["budget"].astype(float) == 5.0) & (t["variant"] == "first")]
        t = t.assign(ttd=np.where(t["detected"].astype(bool), t["ttd"].astype(float), np.inf), cfg=r.cfg, ds=r.ds)
        rows.append(t[["ds", "cfg", "ep_id", "group", "ttd"]])
    E = pd.concat(rows).groupby(["ds", "cfg", "group", "ep_id"], as_index=False)["ttd"].median()
    T3 = E.groupby(["ds", "group", "cfg"]).agg(n=("ttd", "size"), det=("ttd", lambda x: float(np.isfinite(x).mean())),
                                                med_ttd_min=("ttd", lambda x: float(np.median(x) / 60))).round(2)
    T3.to_csv(od / "diag_T3.csv")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 400)
    print("\n== T1: testte gerçekleşen yanlış alarm olayı / saat (hedef = B) ==")
    print(T1.to_string())
    print("\n== T2: B=5 tespit oranı ve şans düzeyi ==")
    print(T2.to_string())
    print("\n== T3: aile × yapılandırma (B=5; tespit oranı / medyan TTD dk) ==")
    w = T3.reset_index().pivot_table(index=["ds", "group", "n"], columns="cfg", values="det").round(2)
    print(w.to_string())
    print(f"\nDosyalar: {od}/diag_T*.csv")


if __name__ == "__main__":
    main()
