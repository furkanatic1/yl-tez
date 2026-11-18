#!/usr/bin/env python3
"""K63 negatif kontrol (keşifsel): "saldırı host'ları zaten hep aykırı mı?"

Host permütasyonu alarmların saldırı host'larında yoğunlaştığını gösterir, ama host kimliği artefaktını (bu host'lar
saldırıdan bağımsız olarak hep yüksek skor alıyor) dışlamaz. Burada her epizod için, epizod öznesinin SALDIRI ÖNCESİ
dönemdeki alarm olayı hızı (gün başı → t0 − 15 dk; B=5 eşiği, 300 sn bekleme) aynı dönemdeki epizoda karışmamış
host'ların host başına hızıyla karşılaştırılır; ayrıca öznenin epizod sırasındaki hızı verilir.
  oran_önce = özne önce / diğer host'lar önce (≈ 1: host kimliği artefaktı yok; ≫ 1: özne saldırıdan önce de aykırı)
Yalnız öncesi ≥ 30 dk olan epizodlar. Kullanım: .venv/bin/python -I scripts/neg_control.py ['*_main'] [--thr-file recal.json]
Çıktı: /data/results/stats3/neg_control.csv + ekrana özet.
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
from yltez.evaluate import alarm_events  # noqa: E402
from yltez.episodes_hosts import episodes_with_hosts  # noqa: E402
from evaluate_runs import TEST_DAYS, day_bounds  # noqa: E402

GAP, MIN_PRE = 900.0, 1800.0


def run_rows(rd, thr_file, budget):
    cfg = json.loads((rd / "config.json").read_text())
    thr = float(json.loads((rd / thr_file).read_text())["thresholds"][str(float(budget))])
    sc = pd.read_parquet(rd / "scores_test.parquet", columns=["day", "t", "h1", "h2", "score", "cls"])
    sc = sc[np.isfinite(sc["score"])].reset_index(drop=True)
    ev = alarm_events(sc, thr, float(cfg.get("refractory", 300.0)))
    eps = episodes_with_hosts(cfg["ds"], TEST_DAYS[(cfg["ds"], cfg["fold"])])
    bounds = day_bounds(sc)
    rows = []
    for day, ed in eps.groupby("day"):
        lo = bounds.get(day, (np.nan,))[0]
        hosts_day = set(sc.loc[sc["day"] == day, "h1"].dropna()) | set(sc.loc[sc["day"] == day, "h2"].dropna())
        involved = set().union(*ed["hosts"])
        others = hosts_day - involved
        evd = ev[ev["day"] == day] if "day" in ev.columns else ev
        for e in ed.itertuples():
            hi = e.t0 - GAP
            if not np.isfinite(lo) or hi - lo < MIN_PRE or not others:
                continue
            h = (hi - lo) / 3600.0
            pre = evd[(evd["t"] >= lo) & (evd["t"] < hi)]
            subj = float((pre["host"] == e.subject).sum() / h)
            oth = float(pre["host"].isin(others).sum() / (len(others) * h))
            dur = max((e.t_end - e.t0) / 3600.0, 1 / 12)
            during = float(((evd["host"] == e.subject) & (evd["t"] >= e.t0) & (evd["t"] <= e.t_end)).sum() / dur)
            rows.append(dict(run_id=rd.name, kat=cfg["fold"], cfg=f"{cfg['sensor'][:2]}|{cfg['context'][:4]}|{cfg['det']}",
                             seed=cfg["seed"], ep_id=e.ep_id, group=e.group, pre_hours=h, subj_pre=subj, others_pre=oth,
                             subj_any_pre=subj > 0, subj_during=during))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern", nargs="?", default="*_main")
    ap.add_argument("--thr-file", default="recal.json")
    ap.add_argument("--budget", type=float, default=5.0)
    a = ap.parse_args()
    rows = []
    runs = [pathlib.Path(p) for p in sorted(glob.glob(str(ROOT / "results/runs" / a.pattern)))]
    runs = [r for r in runs if (r / "scores_test.parquet").exists() and (r / a.thr_file).exists()]
    print(f"{len(runs)} koşu", flush=True)
    for k, rd in enumerate(runs, 1):
        try:
            rows += run_rows(rd, a.thr_file, a.budget)
        except Exception as e:  # noqa: BLE001
            print(f"HATA {rd.name}: {e!r}", flush=True)
        if k % 20 == 0:
            print(f"[{k}/{len(runs)}]", flush=True)
    D = pd.DataFrame(rows)
    od = ROOT / "results/stats3"
    od.mkdir(parents=True, exist_ok=True)
    D.to_csv(od / "neg_control.csv", index=False)
    E = D.groupby(["kat", "cfg", "ep_id", "group"], as_index=False)[["pre_hours", "subj_pre", "others_pre", "subj_during"]].mean()
    S = E.groupby(["kat", "cfg"]).agg(n_ep=("ep_id", "size"), pre_sa=("pre_hours", "median"),
                                      özne_önce=("subj_pre", "mean"), diğer_önce=("others_pre", "mean"),
                                      özne_önce_alarm_payı=("subj_pre", lambda x: float((x > 0).mean())),
                                      özne_sırasında=("subj_during", "mean"))
    S["oran_önce"] = S["özne_önce"] / S["diğer_önce"].where(S["diğer_önce"] > 0)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 300)
    print("\n== Negatif kontrol: alarm olayı / host-saat, saldırı ÖNCESİ (özne ↔ epizoda karışmamış host'lar) ve sırasında ==")
    print(S.round(3).to_string())
    print(f"\nDosya: {od / 'neg_control.csv'}")


if __name__ == "__main__":
    main()
