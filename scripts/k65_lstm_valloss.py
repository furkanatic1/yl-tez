#!/usr/bin/env python3
"""K65 A7 (KEŞİFSEL; sonuçlar görüldükten sonra, sapma kaydı 2026-12-12): LSTM-AE sekans uzunluğunun ETİKETSİZ seçimi.

Soru (hakem itirazı "ayarlanmamış referans"): L, test etiketi kullanmadan, yalnız doğrulama yeniden yapılandırma kaybıyla
seçilseydi hangi L seçilirdi ve o L'nin tespit sonucu ne olurdu? Etiketle ayar test sızıntısı olurdu; doğrulama kaybı
gözetimsiz kurulumda kullanılabilecek tek ölçüt.
Seçim kuralı: her (veri seti/kat, sensör) için tohum ortalamalı en iyi doğrulama kaybı (min val_loss_history) en küçük
olan L ∈ {10, 30, 50}. Not: kayıp, öznitelik ve zaman adımı başına MSE'dir; farklı L'lerde doğrulama sekanslarının
bileşimi biraz farklıdır (uzun L daha fazla başlangıç penceresini düşürür), bu yüzden karşılaştırma yaklaşıktır.
Seçilen L'lerle "etiketsiz ayarlı LSTM" havuz RMST₆₀'ı hesaplanır ve aynı epizodlarda Dense AE (pencere) ile
eşleştirilmiş farkı (epizod bootstrap %95 GA) verilir.
Kaynaklar: L=30 koşuları *_W300L30_lstm_*_main (TTD: --main-eval, varsayılan eval3); L=10/50 koşuları *_abl
(TTD: --abl-eval, varsayılan eval_L); AE: *_W300_ae_*_main (eval3).
Kullanım: .venv/bin/python -u -I scripts/k65_lstm_valloss.py [--out k65]
Çıktı: /data/results/<out>/lstm_valloss.csv, lstm_selected.csv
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


def run_table():
    rows = []
    for rep in sorted(glob.glob(str(ROOT / "results/runs/*_W300L*_lstm_*/report.json"))):
        rd = pathlib.Path(rep).parent
        if not (rd.name.endswith("_main") or rd.name.endswith("_abl")):
            continue
        r = json.loads(pathlib.Path(rep).read_text())
        c = json.loads((rd / "config.json").read_text())
        h = r.get("val_loss_history") or []
        if not h:
            continue
        rows.append(dict(run_id=rd.name, ds=c["ds"], fold=c["fold"], sensor=c["sensor"], L=int(c.get("L", 30)), seed=c["seed"],
                         tag="main" if rd.name.endswith("_main") else "abl", best_val=float(np.min(h)), last_val=float(h[-1]),
                         epochs=len(h), fit_min=r.get("t_fit_s", np.nan) / 60))
    return pd.DataFrame(rows)


def ttd_episode(run_ids, eval_dir, budget=5.0):
    """Koşu listesi için epizod başına tohum medyanı TTD (ana kol, ilk eşik aşımı)."""
    T = []
    for rid in run_ids:
        p = ROOT / "results" / eval_dir / f"ttd_{rid}.parquet"
        if not p.exists():
            continue
        t = pd.read_parquet(p)
        t = t[(t["arm"] == "main") & (t["budget"].astype(float) == budget) & (t["variant"] == "first")]
        T.append(t.assign(run_id=rid))
    if not T:
        return pd.Series(dtype=float)
    T = pd.concat(T, ignore_index=True)
    T["ttd"] = np.where(T["detected"].astype(bool), T["ttd"].astype(float), np.inf)
    return T.groupby("ep_id")["ttd"].median()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="k65")
    ap.add_argument("--main-eval", default="eval3")
    ap.add_argument("--abl-eval", default="eval_L")
    a = ap.parse_args()
    od = ROOT / "results" / a.out
    od.mkdir(parents=True, exist_ok=True)
    R = run_table()
    if R.empty:
        raise SystemExit("LSTM koşusu bulunamadı")
    R.to_csv(od / "lstm_valloss.csv", index=False)
    G = R.groupby(["ds", "fold", "sensor", "L"]).agg(n=("seed", "nunique"), best_val=("best_val", "mean"),
                                                     best_val_sd=("best_val", "std"), epochs=("epochs", "mean"),
                                                     fit_min=("fit_min", "mean")).reset_index()
    sel = G.loc[G.groupby(["ds", "fold", "sensor"])["best_val"].idxmin(), ["ds", "fold", "sensor", "L"]].rename(columns={"L": "L_sec"})
    pd.set_option("display.width", 200)
    print("*** KEŞİFSEL (K65 A7) ***\n== Doğrulama kaybı (tohum ortalaması) ==")
    print(G.round(6).to_string(index=False))
    print("\n== Etiketsiz seçim (en küçük doğrulama kaybı) ==")
    print(sel.to_string(index=False))
    sel.to_csv(od / "lstm_selected.csv", index=False)
    # seçilen L'lerle havuz RMST ve Dense AE ile eşleştirilmiş fark
    rng = np.random.default_rng(7)
    rows = []
    for sensor in sorted(R["sensor"].unique()):
        lstm_ep, ae_ep = [], []
        for r in sel[sel["sensor"] == sensor].itertuples():
            ids = R[(R["ds"] == r.ds) & (R["fold"] == r.fold) & (R["sensor"] == sensor) & (R["L"] == r.L_sec)]["run_id"].tolist()
            ev = a.main_eval if r.L_sec == 30 else a.abl_eval
            lstm_ep.append(ttd_episode(ids, ev))
            ae_ids = [pathlib.Path(p).name for p in glob.glob(str(ROOT / f"results/runs/{r.ds}_{r.fold}_{sensor}_W300_ae_s*_main"))]
            ae_ep.append(ttd_episode(ae_ids, a.main_eval))
        x, y = pd.concat(lstm_ep), pd.concat(ae_ep)
        common = x.index.intersection(y.index)
        d = np.minimum(x.loc[common].to_numpy(float), TAU) - np.minimum(y.loc[common].to_numpy(float), TAU)
        idx = rng.integers(0, len(d), size=(5000, len(d))) if len(d) else None
        bd = d[idx].mean(1) if idx is not None else np.array([np.nan])
        rows.append(dict(sensor=sensor, n_ep=len(d), lstm_sec_rmst60=float(np.minimum(x.loc[common], TAU).mean() / 60),
                         ae_rmst60=float(np.minimum(y.loc[common], TAU).mean() / 60), fark_dk=float(d.mean() / 60),
                         ci_lo=float(np.quantile(bd, 0.025) / 60), ci_hi=float(np.quantile(bd, 0.975) / 60),
                         lstm_tespit=float(np.isfinite(x.loc[common]).mean()), ae_tespit=float(np.isfinite(y.loc[common]).mean())))
    S = pd.DataFrame(rows)
    S.to_csv(od / "lstm_selected_vs_ae.csv", index=False)
    print("\n== Seçilen L'lerle LSTM-AE − Dense AE (pencere; havuz; RMST₆₀ dk, epizod bootstrap %95 GA) ==")
    print(S.round(3).to_string(index=False))
    print(f"\nDosyalar: {od}")


if __name__ == "__main__":
    main()
