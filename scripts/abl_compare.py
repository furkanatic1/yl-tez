#!/usr/bin/env python3
"""Ablasyon karşılaştırması (plan §3; betimsel, Holm yok): beacon (yok / naif ↔ düzeltilmiş) ve pencere uzunluğu
(W = 60 / 900 ↔ 300). Referans: ana koşular (W=300, beacon düzeltilmiş; /data/results/eval3, K55 eşikleri; pencere koşularında eval2 ile aynı).
Ablasyon koşuları: /data/results/eval_abl (evaluate_runs.py '*_abl' --out eval_abl; eşikler report.json, K55 sonrası kod).
Birim epizod; tohum medyanı TTD; eşleştirilmiş RMST₆₀ farkı (ablasyon − referans) + epizod bootstrap %95 GA.
Ayrıca derin katman (Botnet + Infiltration) ve 2018 Bot tespit oranı (C2 bulgusunun beacon özniteliklerine bağımlılığı).
Kullanım: .venv/bin/python -I scripts/abl_compare.py [--budget 5] [--boot 10000]
Çıktı: /data/results/stats_abl/abl_compare.csv + ekrana tablo.
"""
import argparse
import glob
import os
import pathlib
import re

import numpy as np
import pandas as pd

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
TAU = 3600.0
DEEP = ("Botnet", "Infiltration")


def load(eval_dir, tag, budget):
    S = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(ROOT / "results" / eval_dir / "summary_*.csv")))], ignore_index=True)
    S = S[S["run_id"].str.endswith(f"_{tag}") & (S["context"] == "window") & (S["arm"] == "main") & (S["budget"] == budget)]
    S = S[S["det"].isin(["if", "ecod", "ae"])].copy()
    S["W"] = S["run_id"].map(lambda r: int(re.search(r"_W(\d+)_", r).group(1)))
    S["beacon"] = S["run_id"].map(lambda r: (re.search(r"_b(none|naive)_", r) or [None, "ext"])[1])
    T = []
    for r in S.drop_duplicates("run_id").itertuples():
        t = pd.read_parquet(ROOT / "results" / eval_dir / f"ttd_{r.run_id}.parquet")
        t = t[(t["arm"] == "main") & (t["budget"].astype(float) == budget) & (t["variant"] == "first")]
        T.append(t.assign(ds=r.ds, sensor=r.sensor, det=r.det, W=r.W, beacon=r.beacon, seed=r.seed))
    T = pd.concat(T, ignore_index=True)
    T["ttd"] = np.where(T["detected"].astype(bool), T["ttd"].astype(float), np.inf)
    E = T.groupby(["ds", "sensor", "det", "W", "beacon", "ep_id", "group", "day"], as_index=False)["ttd"].median()
    F = S.groupby(["ds", "sensor", "det", "W", "beacon"])["fa_per_hour"].mean()
    return E, F


def paired(a, b, boot, seed):
    d = np.minimum(a, TAU) - np.minimum(b, TAU)
    idx = np.random.default_rng(seed).integers(0, len(d), size=(boot, len(d)))
    bd = d[idx].mean(1)
    return float(d.mean() / 60), float(np.quantile(bd, 0.025) / 60), float(np.quantile(bd, 0.975) / 60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=5.0)
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    Er, Fr = load("eval3", "main", a.budget)  # eval2 ile pencere koşularında aynı (K59 yalnız akış FA paydası)
    Ea, Fa = load("eval_abl", "abl", a.budget)
    E = pd.concat([Er, Ea], ignore_index=True)
    F = pd.concat([Fr, Fa])
    key = ["sensor", "det"]
    rows = []
    comps = [("beacon yok", dict(beacon="none", W=300)), ("beacon naif", dict(beacon="naive", W=300)),
             ("W=60", dict(beacon="ext", W=60)), ("W=900", dict(beacon="ext", W=900))]
    ref = E[(E["beacon"] == "ext") & (E["W"] == 300)].set_index(key + ["ep_id"]).sort_index()
    for i, (name, lv) in enumerate(comps):
        sub = E[(E["beacon"] == lv["beacon"]) & (E["W"] == lv["W"])]
        for (s, d), g in sub.groupby(key):
            g = g.set_index("ep_id")
            try:
                r = ref.loc[(s, d)]
            except KeyError:
                continue
            common = g.index.intersection(r.index)
            if not len(common):
                continue
            A, B = g.loc[common, "ttd"].to_numpy(float), r.loc[common, "ttd"].to_numpy(float)
            diff, lo, hi = paired(A, B, a.boot, 100 + i)
            deep = g.loc[common, "group"].isin(DEEP).to_numpy()
            bot18 = (g.loc[common, "group"] == "Botnet").to_numpy() & g.loc[common, "day"].astype(str).str.contains("2018").to_numpy()
            fa = lambda ds, bb, W: float(F.get((ds, s, d, W, bb), np.nan))  # noqa: E731
            rows.append(dict(ablasyon=name, sensor=s, det=d, n_ep=len(common),
                             det_abl=float(np.isfinite(A).mean()), det_ref=float(np.isfinite(B).mean()),
                             rmst60_abl=float(np.mean(np.minimum(A, TAU)) / 60), rmst60_ref=float(np.mean(np.minimum(B, TAU)) / 60),
                             diff_min=diff, ci_lo=lo, ci_hi=hi,
                             deep_det_abl=float(np.isfinite(A[deep]).mean()), deep_det_ref=float(np.isfinite(B[deep]).mean()),
                             bot18_det_abl=float(np.isfinite(A[bot18]).mean()) if bot18.any() else np.nan,
                             bot18_det_ref=float(np.isfinite(B[bot18]).mean()) if bot18.any() else np.nan,
                             fa17_abl=fa("cic2017", lv["beacon"], lv["W"]), fa17_ref=fa("cic2017", "ext", 300),
                             fa18_abl=fa("cic2018", lv["beacon"], lv["W"]), fa18_ref=fa("cic2018", "ext", 300)))
    R = pd.DataFrame(rows)
    od = ROOT / "results/stats_abl"
    od.mkdir(parents=True, exist_ok=True)
    R.to_csv(od / "abl_compare.csv", index=False)
    pd.set_option("display.width", 240)
    print(f"== Ablasyon − referans (pencere W=300, beacon düzeltilmiş); B={a.budget:.0f}; RMST₆₀ dk; negatif fark = ablasyon daha hızlı ==")
    print(R.round(3).to_string(index=False))
    print(f"\nDosya: {od / 'abl_compare.csv'}")


if __name__ == "__main__":
    main()
