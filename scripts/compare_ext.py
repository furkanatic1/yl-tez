#!/usr/bin/env python3
"""Genişletilmiş kuyruk karşılaştırmaları (betimsel; Holm yok, plan §3/§10/§11.7). Birim epizod; tohum medyanı TTD;
eşleştirilmiş RMST₆₀ farkı (varyant − referans, dk) + epizod bootstrap %95 GA; FA/saat tohum ortalaması.

  dport : akış + hedef port kategorik  ↔ ana akış (eval3)              [eval_dport]
  guard : 2018 güvenlik payı 0/30/120 dk ↔ ana (60 dk; eval3)          [eval_guard]
  L     : LSTM sekans uzunluğu 10/50   ↔ ana L=30 (eval3)              [eval_L; post_L bitince]
  xcal  : eşik başka günde (Per) kalibre ↔ aynı modelin doğrulama eşiği [eval_xcal_cal ↔ eval_xcal_val]
  lodo  : Çar 28-02-2018 (Infiltration) dışarıda bırakılan gün: betimsel tablo + şans düzeyi [eval_lodo]
Referans eşikler: ana koşular recal.json (K55), test süresi K59; varyant koşular K55 sonrası kodla eğitildi (report.json).
Kullanım: .venv/bin/python -I scripts/compare_ext.py [--only dport,guard,L,xcal,lodo] [--budget 5] [--boot 10000]
Çıktı: /data/results/stats_ext/<karşılaştırma>.csv + ekrana tablo.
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
KEY = ["ds", "base_fold", "sensor", "context", "det", "seed"]
GRP = ["sensor", "context", "det"]


def summary(eval_dir, budget, suffix=None):
    fs = sorted(glob.glob(str(ROOT / "results" / eval_dir / "summary_*.csv")))
    if not fs:
        return None
    S = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True).drop_duplicates(["run_id", "arm", "budget"])
    S = S[(S["arm"] == "main") & (S["budget"].astype(float) == budget)].copy()
    if suffix:
        S = S[S["run_id"].str.endswith(suffix)]
    S["base_fold"] = S["fold"].astype(str).str.replace(r"_g\d+$", "", regex=True)
    S["guard"] = S["fold"].astype(str).str.extract(r"_g(\d+)$")[0].fillna("60")
    S["L"] = S["run_id"].str.extract(r"_W\d+L(\d+)_")[0]
    return S


def ttd(eval_dir, run_id, budget):
    t = pd.read_parquet(ROOT / "results" / eval_dir / f"ttd_{run_id}.parquet")
    t = t[(t["arm"] == "main") & (t["budget"].astype(float) == budget) & (t["variant"] == "first")]
    return pd.Series(np.where(t["detected"].astype(bool), t["ttd"].astype(float), np.inf), index=t["ep_id"].to_numpy()), \
        t.drop_duplicates("ep_id").set_index("ep_id")[["group", "day"]]


def paired(a, b, boot, seed):
    d = np.minimum(a, TAU) - np.minimum(b, TAU)
    bd = d[np.random.default_rng(seed).integers(0, len(d), size=(boot, len(d)))].mean(1)
    return float(d.mean() / 60), float(np.quantile(bd, 0.025) / 60), float(np.quantile(bd, 0.975) / 60)


def compare(name, V, v_dir, R, r_dir, budget, boot, level_col):
    """V: varyant özet satırları, R: referans; KEY üzerinden koşu eşleştirme, epizod üzerinden tohum medyanı."""
    rows = []
    Rk = R.set_index(KEY)
    for (lv, *g), sub in V.groupby([level_col] + GRP):
        A, B, F_a, F_b, meta = {}, {}, [], [], None
        for r in sub.itertuples():
            k = tuple(getattr(r, c) for c in KEY)
            if k not in Rk.index:
                continue
            ref = Rk.loc[[k]].iloc[0]
            ta, m = ttd(v_dir, r.run_id, budget)
            tb, _ = ttd(r_dir, ref["run_id"], budget)
            common = ta.index.intersection(tb.index)
            for e in common:
                A.setdefault(e, []).append(ta[e])
                B.setdefault(e, []).append(tb[e])
            F_a.append(r.fa_per_hour)
            F_b.append(ref["fa_per_hour"])
            meta = m if meta is None else pd.concat([meta, m[~m.index.isin(meta.index)]])  # epizod bilgisi bütün koşulardan
        if not A:
            continue
        eps = sorted(A)
        a = np.array([np.median(A[e]) for e in eps])
        b = np.array([np.median(B[e]) for e in eps])
        diff, lo, hi = paired(a, b, boot, 7)
        deep = meta.reindex(eps)["group"].isin(["Botnet", "Infiltration"]).to_numpy()
        rows.append(dict(karş=name, seviye=lv, sensor=g[0], context=g[1], det=g[2], n_run=len(F_a), n_ep=len(eps),
                         det_v=float(np.isfinite(a).mean()), det_ref=float(np.isfinite(b).mean()),
                         rmst60_v=float(np.minimum(a, TAU).mean() / 60), rmst60_ref=float(np.minimum(b, TAU).mean() / 60),
                         diff_min=diff, ci_lo=lo, ci_hi=hi,
                         deep_det_v=float(np.isfinite(a[deep]).mean()) if deep.any() else np.nan,
                         deep_det_ref=float(np.isfinite(b[deep]).mean()) if deep.any() else np.nan,
                         fa_v=float(np.mean(F_a)), fa_ref=float(np.mean(F_b))))
    return pd.DataFrame(rows)


def show(title, D, od, fname):
    if D is None or not len(D):
        print(f"\n== {title}: veri yok (değerlendirme bitmemiş olabilir) ==")
        return
    D.to_csv(od / fname, index=False)
    print(f"\n== {title} ==")
    print(D.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="dport,guard,L,xcal,lodo")
    ap.add_argument("--budget", type=float, default=5.0)
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    only = set(a.only.split(","))
    od = ROOT / "results/stats_ext"
    od.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    B = a.budget
    print(f"B={B:.0f}; fark = varyant − referans (RMST₆₀ dk; negatif = varyant daha hızlı); FA = yanlış alarm olayı/saat")
    R = summary("eval3", B, "_main")
    if "dport" in only and (V := summary("eval_dport", B, "_dport")) is not None:
        V["lv"] = "dport"
        show("dport: akış + hedef port ↔ ana akış", compare("dport", V, "eval_dport", R, "eval3", B, a.boot, "lv"), od, "dport.csv")
    if "guard" in only and (V := summary("eval_guard", B, "_guard")) is not None:
        show("guard: güvenlik payı (dk) ↔ ana 60 dk (2018, tohum 11)",
             compare("guard", V, "eval_guard", R, "eval3", B, a.boot, "guard"), od, "guard.csv")
    if "L" in only and (V := summary("eval_L", B, "_abl")) is not None:
        show("L: LSTM sekans uzunluğu ↔ ana L=30", compare("L", V, "eval_L", R, "eval3", B, a.boot, "L"), od, "L.csv")
    if "xcal" in only:
        Vc, Vv = summary("eval_xcal_cal", B, "_xcal"), summary("eval_xcal_val", B, "_xcal")
        if Vc is not None and Vv is not None:
            Vc["lv"] = "cal(Per)"
            D = compare("xcal", Vc, "eval_xcal_cal", Vv, "eval_xcal_val", B, a.boot, "lv")
            D = D.rename(columns={"fa_v": "fa_cal", "fa_ref": "fa_val", "det_v": "det_cal", "det_ref": "det_val",
                                  "rmst60_v": "rmst60_cal", "rmst60_ref": "rmst60_val"})
            D["|fa−B| val→cal"] = (D["fa_val"] - B).abs().round(2).astype(str) + " → " + (D["fa_cal"] - B).abs().round(2).astype(str)
            show("xcal: Cuma testi, eşik Çar doğrulaması (val) ↔ Per (cal); hedef FA = B", D, od, "xcal.csv")
    if "lodo" in only and (V := summary("eval_lodo", B, "_lodo")) is not None:
        D = V.groupby(GRP).agg(n_run=("run_id", "nunique"), n_ep=("n_episodes", "first"), det_rate=("det_rate", "mean"),
                               chance=("chance_det_rate", "mean"), rmst60_min=("rmst_60", lambda x: float(np.mean(x) / 60)),
                               fa=("fa_per_hour", "mean"), pr_auc=("pr_auc", "mean")).reset_index()
        D["det−chance"] = D["det_rate"] - D["chance"]
        show("lodo: Çar 28-02-2018 testi (eğitim Per + Cum), betimsel", D, od, "lodo.csv")
    print(f"\nDosyalar: {od}")


if __name__ == "__main__":
    main()
