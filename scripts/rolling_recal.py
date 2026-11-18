#!/usr/bin/env python3
"""K63 keşifsel: kayan pencereyle ETİKETSİZ yeniden kalibrasyon (yeniden eğitim yok; yalnız test skorları).

Operasyonel soru (K60): eşik doğrulama gününden taşınmak yerine, sahada son `win` saatin skorlarıyla periyodik olarak
yeniden ayarlansa B=5 bütçesi tutar mı, tespit süresi ne olur? Her gün, `step` saatlik dilimler; dilimin eşiği, dilimden
önceki `win` saatteki BÜTÜN test örneklerinde (etiket kullanılmaz; saldırı trafiği de dahil — sahadaki gibi) saatte
B alarm olayı veren en küçük eşik. Günün ilk `win` saatinde doğrulama eşiği (recal.json) kullanılır.
Uyarı: saldırı uzun sürerse kendi alarmlarını eşiği yükselterek bastırabilir (öz-maskeleme); bu da ölçülen şeyin parçası.
Aynı hatla "static" (doğrulama eşiği) de hesaplanır -> eşleştirilmiş karşılaştırma (rolling − static).
Kullanım: .venv/bin/python -u -I scripts/rolling_recal.py ['*_main'] [--win 2] [--step 0.5] [--budget 5] [--summary-only]
Çıktı: /data/results/rolling/{rows.csv, ttd.parquet, summary.csv}
"""
import argparse
import glob
import json
import os
import pathlib
import sys
import time

import numpy as np
import pandas as pd

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from yltez.evaluate import alarm_events, alarm_hits, classify_events, ttd_table  # noqa: E402
from yltez.episodes_hosts import episodes_with_hosts  # noqa: E402
from evaluate_runs import TEST_DAYS, day_bounds, test_hours  # noqa: E402

TAU = 3600.0
OD = ROOT / "results/rolling"


def calib(inst, budget, hours, refr):
    """Saatte <= budget alarm olayı veren en küçük eşik; alarm_events yalnız eşiği aşanlara baktığı için arama üst
    kantillerle daraltılır (sonuç calibrate_threshold ile aynı)."""
    s = inst["score"].to_numpy()
    ev = lambda th: len(alarm_events(inst, th, refr)) / hours  # noqa: E731
    sub = inst
    for q in (0.999, 0.99, 0.9):
        th = float(np.quantile(s, q))
        if ev(th) > budget:
            sub = inst[inst["score"] >= th]
            break
    cand = np.unique(sub["score"].to_numpy())
    lo, hi = 0, len(cand) - 1
    if ev(cand[hi]) > budget:
        return float(np.nextafter(cand[hi], np.inf))
    while lo < hi:
        mid = (lo + hi) // 2
        if ev(cand[mid]) <= budget:
            hi = mid
        else:
            lo = mid + 1
    return float(cand[lo])


def evaluate(sc, eps, thr_vec, refr, hours):
    x = sc.assign(score=sc["score"].to_numpy() - thr_vec)
    hits, ev = alarm_hits(x, 0.0), alarm_events(x, 0.0, refr)
    kinds = classify_events(ev, eps) if len(ev) else pd.Series(dtype=object)
    tt = ttd_table(eps, hits)
    return dict(fa_per_hour=float((kinds == "false").sum() / hours), det_rate=float(tt["detected"].mean()),
                rmst60_min=float(np.minimum(tt["ttd"].to_numpy(float), TAU).mean() / 60)), tt


def one(rd, a):
    cfg = json.loads((rd / "config.json").read_text())
    thr0 = float(json.loads((rd / "recal.json").read_text())["thresholds"][str(float(a.budget))])
    refr = float(cfg.get("refractory", 300.0))
    sc = pd.read_parquet(rd / "scores_test.parquet", columns=["day", "t", "h1", "h2", "score", "cls"])
    sc = sc[np.isfinite(sc["score"])].sort_values("t", kind="mergesort").reset_index(drop=True)
    eps = episodes_with_hosts(cfg["ds"], TEST_DAYS[(cfg["ds"], cfg["fold"])])
    hours = test_hours(sc)
    tv = np.full(len(sc), thr0)
    n_seg, n_fb = 0, 0
    W, S = a.win * 3600.0, a.step * 3600.0
    for day, (lo, hi) in day_bounds(sc).items():
        dmask = (sc["day"] == day).to_numpy()
        t = sc["t"].to_numpy(float)
        start = lo + W
        while start < hi + S:
            seg = dmask & (t >= start) & (t < start + S)
            if seg.any():
                n_seg += 1
                cw = sc[dmask & (t >= start - W) & (t < start)]
                h = test_hours(cw) if len(cw) else 0.0
                if h >= 0.5 * a.win:
                    tv[seg] = calib(cw, a.budget, h, refr)
                else:
                    n_fb += 1
            start += S
    base = dict(run_id=rd.name, ds=cfg["ds"], fold=cfg["fold"], sensor=cfg["sensor"], context=cfg["context"], det=cfg["det"],
                seed=cfg["seed"], n_seg=n_seg, n_fallback=n_fb)
    rows, tts = [], []
    for name, vec in (("static", np.full(len(sc), thr0)), ("rolling", tv)):
        m, tt = evaluate(sc, eps, vec, refr, hours)
        rows.append(dict(base, variant=name, **m))
        tts.append(tt.assign(run_id=rd.name, variant=name))
    return rows, tts


def summarize():
    R = pd.read_csv(OD / "rows.csv")
    T = pd.read_parquet(OD / "ttd.parquet").merge(R[["run_id", "fold", "sensor", "context", "det"]].drop_duplicates(), on="run_id")
    T["cfg"] = T["sensor"].str[:2] + "|" + T["context"].str[:4] + "|" + T["det"]
    T["ttd"] = np.where(T["detected"].astype(bool), T["ttd"].astype(float), np.inf)
    E = T.groupby(["fold", "cfg", "ep_id", "variant"])["ttd"].median().unstack("variant").dropna()
    rows = []
    for (kat, cfg), g in E.groupby(level=[0, 1]):
        d = np.minimum(g["rolling"].to_numpy(), TAU) - np.minimum(g["static"].to_numpy(), TAU)
        bd = d[np.random.default_rng(5).integers(0, len(d), size=(5000, len(d)))].mean(1)
        rr = R[(R["fold"] == kat) & (R["sensor"].str[:2] + "|" + R["context"].str[:4] + "|" + R["det"] == cfg)]
        fa = rr.groupby("variant")["fa_per_hour"].mean()
        rows.append(dict(kat=kat, cfg=cfg, n_ep=len(d), fa_static=fa.get("static"), fa_rolling=fa.get("rolling"),
                         det_static=float(np.isfinite(g["static"]).mean()), det_rolling=float(np.isfinite(g["rolling"]).mean()),
                         rmst60_static=float(np.minimum(g["static"], TAU).mean() / 60),
                         rmst60_rolling=float(np.minimum(g["rolling"], TAU).mean() / 60),
                         diff_min=float(d.mean() / 60), ci_lo=float(np.quantile(bd, .025) / 60), ci_hi=float(np.quantile(bd, .975) / 60)))
    D = pd.DataFrame(rows)
    D.to_csv(OD / "summary.csv", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 300)
    print("\n== Kayan pencere (etiketsiz) yeniden kalibrasyon ↔ doğrulama eşiği; B=5; fark = rolling − static (RMST₆₀ dk) ==")
    print(D.round(2).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern", nargs="?", default="*_main")
    ap.add_argument("--win", type=float, default=2.0)
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--budget", type=float, default=5.0)
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    OD.mkdir(parents=True, exist_ok=True)
    if not a.summary_only:
        runs = [pathlib.Path(p) for p in sorted(glob.glob(str(ROOT / "results/runs" / a.pattern)))]
        runs = [r for r in runs if (r / "scores_test.parquet").exists() and (r / "recal.json").exists()]
        print(f"{len(runs)} koşu; pencere {a.win} sa, adım {a.step} sa", flush=True)
        R, T = [], []
        for k, rd in enumerate(runs, 1):
            t0 = time.time()
            try:
                r, t = one(rd, a)
                R += r
                T += t
                print(f"OK   [{k}/{len(runs)}] {rd.name} FA {r[0]['fa_per_hour']:.1f} -> {r[1]['fa_per_hour']:.1f}/sa "
                      f"RMST {r[0]['rmst60_min']:.1f} -> {r[1]['rmst60_min']:.1f} dk ({time.time() - t0:.0f} sn)", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"HATA [{k}/{len(runs)}] {rd.name}: {e!r}", flush=True)
        pd.DataFrame(R).to_csv(OD / "rows.csv", index=False)
        pd.concat(T, ignore_index=True).to_parquet(OD / "ttd.parquet", index=False)
    summarize()


if __name__ == "__main__":
    main()
