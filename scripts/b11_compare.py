#!/usr/bin/env python3
"""K69 B11 (KEŞİFSEL): host-göreli skor (__hrel) ↔ ham skor, aynı model, eşleştirilmiş karşılaştırma.

Önceden belirlenen okuma (B11 sonuçları görülmeden, 14 Ara):
  CTU-13 s09 : kalibre B = 5'te tespit oranı, ≤ 15 dk tespit, RMST₆₀; host permütasyonu; eşit FA (kâhin) tespit ve RMST₆₀
  CIC 2017/2018 ("zarar vermiyor mu?"): kat başına yapılandırmalar üzerinden ortalama ΔRMST₆₀ = hrel − ham (kalibre ve kâhin);
               ölçüt ΔRMST₆₀ ≤ +5 dk (H2b ile aynı pay); grup kırılımı (Botnet, Infiltration, diğer)
  Yeniden üretim: ham yeniden koşunun test skorları ana koşularla (main / k65dsvdd / k65rule / CTU etiketsiz) aynı mı
Girdi: /data/results/eval_b11, /data/results/explore_b11, /data/results/runs. Çıktı: /data/results/b11/*.csv
Kullanım: .venv/bin/python -I scripts/b11_compare.py [--budget 5]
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
TAG = "_k65hrel"


def g(d, *ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def rmst60(ttd, det):
    t = np.where(det, np.minimum(ttd, 3600.0), 3600.0)
    return float(t.mean() / 60) if len(t) else np.nan


def original_of(cfg):
    ds, fold, s, det, seed = cfg["ds"], cfg["fold"], cfg["sensor"], cfg["det"], cfg["seed"]
    base = f"{ds}_{fold}_{s}_W300_{det}_s{seed}"
    if ds == "ctu13":
        return base
    return base + {"dsvdd": "_k65dsvdd", "rule_beacon": "_k65rule"}.get(det, "_main")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=5.0)
    a = ap.parse_args()
    bk = str(float(a.budget))
    rows, grp_rows, rep_rows = [], [], []
    for rd in sorted(pathlib.Path(p) for p in glob.glob(str(ROOT / f"results/runs/*{TAG}*"))):
        if not (rd.name.endswith(TAG) or rd.name.endswith(TAG + "__hrel")):
            continue
        if not ((rd / "config.json").exists() and (rd / "scores_test.parquet").exists()):
            print(f"tamamlanmamış koşu atlandı: {rd.name}")
            continue
        cfg = json.loads((rd / "config.json").read_text())
        var = "hrel" if rd.name.endswith("__hrel") else "raw"
        E = ROOT / f"results/eval_b11/{rd.name}.json"
        X = ROOT / f"results/explore_b11/{rd.name}.json"
        if not E.exists():
            print(f"değerlendirme yok: {rd.name}")
            continue
        E = json.loads(E.read_text())
        X = json.loads(X.read_text()) if X.exists() else {}
        b = g(E, "arms", "main", "budgets", bk) or {}
        key = dict(ds=cfg["ds"], fold=cfg["fold"], sensor=cfg["sensor"], det=cfg["det"], seed=cfg["seed"], var=var)
        rows.append(dict(key, n_ep=E.get("n_episodes"), det_rate=b.get("det_rate"), within15=g(b, "within", "900"),
                         rmst60=(b["rmst_60"] / 60 if b.get("rmst_60") is not None else None), fa_h=b.get("fa_per_hour"),
                         chance=g(E, "chance", bk, "det_rate", "mean"), p_det=g(X, "perm_cal", "p_det"),
                         p_rmst=g(X, "perm_cal", "p_rmst"), orc_det=g(X, "oracle", "det_rate"),
                         orc_rmst60=g(X, "oracle", "rmst60_min"), orc_p_det=g(X, "perm_oracle", "p_det"),
                         pr_auc=g(E, "arms", "main", "instance", "pr_auc")))
        tp = ROOT / f"results/eval_b11/ttd_{rd.name}.parquet"
        if tp.exists():
            T = pd.read_parquet(tp)
            T = T[(T["arm"] == "main") & (T["budget"].astype(str) == bk) & (T["variant"] == "first")]
            T["grp"] = np.where(T["group"].isin(["Botnet", "Infiltration"]), T["group"], "diğer")
            for gr, t in T.groupby("grp"):
                d = t["detected"].to_numpy(bool)
                grp_rows.append(dict(key, grp=gr, n=len(t), det_rate=float(d.mean()), rmst60=rmst60(t["ttd"].to_numpy(float), d)))
        if var == "raw":  # yeniden üretim: ana koşuyla test skorları
            od = ROOT / "results/runs" / original_of(cfg)
            r = dict(key, original=od.name, found=(od / "scores_test.parquet").exists())
            if r["found"]:
                s1 = pd.read_parquet(rd / "scores_test.parquet", columns=["score"])["score"].to_numpy(float)
                s0 = pd.read_parquet(od / "scores_test.parquet", columns=["score"])["score"].to_numpy(float)
                r["same_n"] = len(s0) == len(s1)
                if r["same_n"]:
                    m = np.isfinite(s0) & np.isfinite(s1)
                    rng = float(np.nanmax(s0) - np.nanmin(s0)) or 1.0
                    r["max_abs_diff_rel"] = float(np.max(np.abs(s0[m] - s1[m])) / rng) if m.any() else None
                    r["spearman"] = float(pd.Series(s0[m]).rank().corr(pd.Series(s1[m]).rank())) if m.sum() > 2 else None
            rep_rows.append(r)
    if not rows:
        print("koşu yok")
        return 1
    od = ROOT / "results/b11"
    od.mkdir(parents=True, exist_ok=True)
    R = pd.DataFrame(rows)
    G = pd.DataFrame(grp_rows)
    P = pd.DataFrame(rep_rows)
    R.to_csv(od / "b11_runs.csv", index=False)
    G.to_csv(od / "b11_groups.csv", index=False)
    P.to_csv(od / "b11_reproduce.csv", index=False)
    k = ["ds", "fold", "sensor", "det", "seed"]
    W = R[R["var"] == "raw"].merge(R[R["var"] == "hrel"], on=k, suffixes=("_raw", "_hrel"))
    for c in ("det_rate", "rmst60", "fa_h", "orc_det", "orc_rmst60", "within15"):
        W[f"d_{c}"] = W[f"{c}_hrel"] - W[f"{c}_raw"]
    W.to_csv(od / "b11_paired.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 200)
    kc = ["ds", "fold", "sensor", "det"]
    C = W.groupby(kc).agg(n=("seed", "size"), det_raw=("det_rate_raw", "mean"), det_hrel=("det_rate_hrel", "mean"),
                          rm_raw=("rmst60_raw", "mean"), rm_hrel=("rmst60_hrel", "mean"), d_rm=("d_rmst60", "mean"),
                          fa_raw=("fa_h_raw", "mean"), fa_hrel=("fa_h_hrel", "mean"),
                          odet_raw=("orc_det_raw", "mean"), odet_hrel=("orc_det_hrel", "mean"), d_orm=("d_orc_rmst60", "mean"),
                          p_hrel=("p_det_hrel", "median")).reset_index()
    C.to_csv(od / "b11_config.csv", index=False)
    print(f"== B11: host-göreli (hrel) ↔ ham, aynı model; B = {a.budget}/sa; tohum ortalaması (p: medyan)")
    print(C.round(3).to_string(index=False))
    print("\n== kat başına ortalama ΔRMST₆₀ (hrel − ham, dk; ölçüt ≤ +5), yapılandırma sayısı ve en kötü yapılandırma")
    F = C.groupby(["ds", "fold"]).agg(configs=("det", "size"), d_rm_mean=("d_rm", "mean"), d_rm_max=("d_rm", "max"),
                                      d_orm_mean=("d_orm", "mean"), d_orm_max=("d_orm", "max"),
                                      n_worse5=("d_rm", lambda v: int((v > 5).sum()))).reset_index()
    F["ölçüt_kalibre"] = np.where(F["d_rm_mean"] <= 5, "geçti", "KALDI")
    F["ölçüt_kâhin"] = np.where(F["d_orm_mean"] <= 5, "geçti", "KALDI")
    print(F.round(2).to_string(index=False))
    if len(G):
        print("\n== grup kırılımı (tohum ve yapılandırma ortalaması): tespit oranı ve RMST₆₀ (dk)")
        H = G.groupby(["ds", "fold", "grp", "var"]).agg(n=("n", "first"), det=("det_rate", "mean"), rm=("rmst60", "mean")).unstack("var")
        print(H.round(3).to_string())
    if len(P):
        print("\n== yeniden üretim (ham yeniden koşu ↔ ana koşu test skorları)")
        Q = P.groupby(["ds", "det"]).agg(n=("found", "size"), found=("found", "sum"),
                                         same_n=("same_n", lambda v: int(sum(x is True for x in v))),
                                         spearman_min=("spearman", "min"), maxdiff_rel=("max_abs_diff_rel", "max")).reset_index()
        print(Q.round(6).to_string(index=False))
    print(f"\nçıktılar: {od}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
