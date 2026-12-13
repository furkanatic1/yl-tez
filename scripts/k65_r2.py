#!/usr/bin/env python3
"""K65 R2 (KEŞİFSEL; 2. tur hakem sentezi V19–V21): mevcut ana koşu skorlarından ek özetler. Yeniden eğitim yok.

  fa    V19 tutarlı yanlış alarm kapsamı: akış bağlamında yoksay sınıfına düşen alarm olayları da yanlış sayılır.
            kalibre eşik: eval3/<koşu>.json (false + ignore) / test saati; eşit FA: explore3_incl (explore_runs --fa-incl-ignore)
  prf   V20 B=5'te alarm olayı kesinliği (doğru / (doğru + yanlış)), epizod duyarlılığı ve F1; yoksay dahil kesinlik ayrıca
  amoc  V20 B ∈ {1, 5, 20}: gerçekleşen FA/saat ↔ RMST₆₀ (kalibre eşik; AMOC benzeri eğri, 3 nokta)
  eq    V21 H2b: LSTM − AE (pencere) farkı için %90 bootstrap GA; üstünlük-yokluğu (alt sınır > −δ) ve eşdeğerlik (GA ⊂ [−δ, δ]),
            δ = 5 dk; kalibre eşik (L30), eşit FA (L30) ve L10 (eval_L) için
Birim epizod; TTD tohum medyanı (tespit edilmeyen = ∞); RMST₆₀ = ort. min(TTD, 60 dk). FA ve olay sayıları tohum başına üç katın
toplamından, tohumlar arası ortalama.
Kullanım: .venv/bin/python -u -I scripts/k65_r2.py [--only fa,prf,amoc,eq] [--boot 10000] [--delta 5]
Çıktı: /data/results/k65/r2_<bölüm>.csv + ekrana tablolar
"""
import argparse
import glob
import json
import os
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
TAU = 3600.0
DETN = {"if": "IF", "ecod": "ECOD", "ae": "AE", "lstm": "LSTM-AE", "maxz": "max-|z|"}


def runs_meta(eval_dir, suffix="_main"):
    rows = []
    for f in sorted(glob.glob(str(ROOT / "results" / eval_dir / f"*{suffix}.json"))):
        r = json.loads(pathlib.Path(f).read_text())
        rows.append(dict(run_id=r["run_id"], ds=r["ds"], fold=r["fold"], sensor=r["sensor"], context=r["context"], det=r["det"],
                         seed=r["seed"], test_hours=r["test_hours"], budgets=r["arms"]["main"]["budgets"]))
    return pd.DataFrame(rows)


def ttd_series(path, budget="5.0", variant="first"):
    t = pd.read_parquet(path)
    if "arm" in t.columns:
        t = t[t["arm"] == "main"]
    t = t[(t["budget"].astype(str) == budget) & (t["variant"] == variant)]
    return pd.Series(np.where(t["detected"].astype(bool), t["ttd"].astype(float), np.inf), index=t["ep_id"].to_numpy())


def ep_median(paths, **kw):
    cols = [ttd_series(p, **kw).rename(str(i)) for i, p in enumerate(paths) if pathlib.Path(p).exists()]
    return pd.concat(cols, axis=1).median(axis=1) if cols else pd.Series(dtype=float)


def rmst(x):
    return float(np.minimum(np.asarray(x, float), TAU).mean() / 60) if len(x) else np.nan


def cfg_key(g):
    return g.groupby(["sensor", "context", "det"])


def fa_rate(g, b, kinds):
    """Tohum başına üç katın toplam olay / toplam saat; tohumlar arası ortalama."""
    v = []
    for _, gs in g.groupby("seed"):
        n = sum(sum(r[b].get(k, 0) for k in kinds) for r in gs["budgets"])
        v.append(n / gs["test_hours"].sum())
    return float(np.mean(v))


def sec_fa(M):
    rows = []
    for (s, c, d), g in cfg_key(M):
        r = dict(sensor=s, context=c, det=DETN[d], fa_kalibre=fa_rate(g, "5.0", ("false",)),
                 fa_kalibre_kapsayici=fa_rate(g, "5.0", ("false", "ignore")))
        ids = list(g["run_id"])
        for name, ed in (("", "explore3"), ("_kapsayici", "explore3_incl" if c == "flow" else "explore3")):
            m = ep_median([ROOT / "results" / ed / f"ttdx_{i}.parquet" for i in ids], variant="oracle")
            r[f"det_esitFA{name}"] = float(np.isfinite(m).mean()) if len(m) else np.nan
            r[f"rmst60_esitFA{name}"] = rmst(m) if len(m) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def sec_prf(M):
    rows = []
    for (s, c, d), g in cfg_key(M):
        prec, prec_i = [], []
        for _, gs in g.groupby("seed"):
            tr = sum(r["5.0"]["true"] for r in gs["budgets"])
            fa = sum(r["5.0"]["false"] for r in gs["budgets"])
            ig = sum(r["5.0"]["ignore"] for r in gs["budgets"])
            prec.append(tr / max(1, tr + fa))
            prec_i.append(tr / max(1, tr + fa + ig))
        m = ep_median([ROOT / "results/eval3" / f"ttd_{i}.parquet" for i in g["run_id"]])
        rec = float(np.isfinite(m).mean())
        p, pi = float(np.mean(prec)), float(np.mean(prec_i))
        f1 = 2 * p * rec / (p + rec) if p + rec > 0 else 0.0
        f1i = 2 * pi * rec / (pi + rec) if pi + rec > 0 else 0.0
        rows.append(dict(sensor=s, context=c, det=DETN[d], olay_kesinligi=p, epizod_duyarliligi=rec, F1=f1,
                         olay_kesinligi_kapsayici=pi, F1_kapsayici=f1i))
    return pd.DataFrame(rows)


def sec_amoc(M):
    rows = []
    for (s, c, d), g in cfg_key(M):
        for b in ("1.0", "5.0", "20.0"):
            m = ep_median([ROOT / "results/eval3" / f"ttd_{i}.parquet" for i in g["run_id"]], budget=b)
            rows.append(dict(sensor=s, context=c, det=DETN[d], B=float(b), fa=fa_rate(g, b, ("false",)),
                             fa_kapsayici=fa_rate(g, b, ("false", "ignore")), tespit=float(np.isfinite(m).mean()), rmst60=rmst(m)))
    return pd.DataFrame(rows)


def boot_ci(d, n, seed, level):
    bd = d[np.random.default_rng(seed).integers(0, len(d), size=(n, len(d)))].mean(1)
    a = (1 - level) / 2
    return float(np.quantile(bd, a)), float(np.quantile(bd, 1 - a))


def sec_eq(M, boot, delta):
    rows = []
    for s in ("zeek", "nfstream"):
        ae = M[(M["sensor"] == s) & (M["context"] == "window") & (M["det"] == "ae")]["run_id"]
        ls = M[(M["sensor"] == s) & (M["context"] == "window") & (M["det"] == "lstm")]["run_id"]
        l10 = [pathlib.Path(p).name[4:-8] for p in glob.glob(str(ROOT / "results/eval_L" / f"ttd_*_{s}_W300L10_lstm_*_abl.parquet"))]
        cases = [("kalibre, L=30", "eval3", ls, "eval3", ae, "first"),
                 ("eşit FA, L=30", "explore3", ls, "explore3", ae, "oracle"),
                 ("kalibre, L=10", "eval_L", l10, "eval3", ae, "first")]
        for name, ed1, r1, ed2, r2, var in cases:
            pre = "ttdx_" if ed1 == "explore3" else "ttd_"
            a = ep_median([ROOT / "results" / ed1 / f"{pre}{i}.parquet" for i in r1], variant=var)
            b = ep_median([ROOT / "results" / ed2 / f"{pre}{i}.parquet" for i in r2], variant=var)
            cm = a.index.intersection(b.index)
            if not len(cm):
                continue
            d = np.minimum(a[cm].to_numpy(), TAU) - np.minimum(b[cm].to_numpy(), TAU)
            lo90, hi90 = boot_ci(d, boot, 17, 0.90)
            dl = delta * 60
            rows.append(dict(sensor=s, karsilastirma=f"LSTM − AE, {name}", n_ep=len(cm), fark_dk=float(d.mean() / 60),
                             ga90_alt=lo90 / 60, ga90_ust=hi90 / 60, ustunluk_yok=bool(lo90 > -dl),
                             esdeger=bool(lo90 > -dl and hi90 < dl)))
    return pd.DataFrame(rows)


def show(title, D, fname):
    print(f"\n== {title} ==")
    if D is None or D.empty:
        print("veri yok")
        return
    D.to_csv(ROOT / "results/k65" / fname, index=False)
    print(D.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="fa,prf,amoc,eq")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--delta", type=float, default=5.0, help="H2b üstünlük-yokluğu / eşdeğerlik marjı (dk)")
    a = ap.parse_args()
    (ROOT / "results/k65").mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    M = runs_meta("eval3")
    print(f"*** KEŞİFSEL (K65 R2) *** {len(M)} ana koşu; B=5 (amoc: 1/5/20)")
    only = set(a.only.split(","))
    if "fa" in only:
        show("V19 yanlış alarm kapsamı: dışlayıcı (birincil) ↔ kapsayıcı (yoksay sınıfı dahil)", sec_fa(M), "r2_fa_kapsam.csv")
    if "prf" in only:
        show("V20 B=5 alarm olayı kesinliği, epizod duyarlılığı, F1", sec_prf(M), "r2_prf.csv")
    if "amoc" in only:
        show("V20 AMOC (kalibre eşik; B = 1, 5, 20)", sec_amoc(M), "r2_amoc.csv")
    if "eq" in only:
        show(f"V21 H2b: LSTM − AE, %90 GA; üstünlük-yokluğu ve eşdeğerlik marjı ±{a.delta:g} dk", sec_eq(M, a.boot, a.delta),
             "r2_h2b_esdegerlik.csv")
    print(f"\nDosyalar: {ROOT / 'results/k65'}")


if __name__ == "__main__":
    main()
