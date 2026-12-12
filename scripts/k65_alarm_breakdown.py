#!/usr/bin/env python3
"""K65 A3 (KEŞİFSEL; sonuçlar görüldükten sonra, sapma kaydı 2026-12-12): B kalibre eşikte alarm olaylarının sınıf kırılımı.

Soru: Ana yanlış alarm sayımı (classify_events) ignore sınıfındaki örneklere düşen alarmları saymaz. Akış bağlamında bu,
attempted, background (R3: İnternet kaynaklı yanıtsız tarama), unmatched ve uncertain kayıtlarına düşen alarmların FA/saat'e
girmemesi demektir. Pencere bağlamında ise bu akışlar pencere özniteliklerine girer, pencere yine benign sayılır ve
onların tetiklediği alarmlar FA'dır. İki bağlamın FA'sı bu yüzden tam karşılaştırılabilir değildir; bu betik farkı ölçer.

Akış koşuları  : ignore olaylarının sınıfa göre sayısı ve saat başına oranı (ign_attempted, ign_background, ...).
Pencere koşuları: yanlış alarm olaylarının (a) saldırısız ve akışlarının çoğu ignore sınıfından olan pencerelere
                  (evaluate_runs 'noign' tanımı) ve (b) saldırısız ve en az bir ignore akışı içeren pencerelere düşen sayısı.
Eşik: koşu dizinindeki --thr-file (varsayılan recal.json, K55); bütçe --budget (varsayılan 5).
Kullanım: .venv/bin/python -u -I scripts/k65_alarm_breakdown.py '*_main' [--budget 5] [--thr-file recal.json] [--out k65]
Çıktı: /data/results/<out>/alarm_breakdown_runs.csv (koşu başına), alarm_breakdown.csv (kat × yapılandırma, tohum ortalaması)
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
import pyarrow.parquet as pq

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from yltez.evaluate import alarm_events, classify_events  # noqa: E402
from yltez.episodes_hosts import episodes_with_hosts  # noqa: E402
from evaluate_runs import TEST_DAYS, test_hours  # noqa: E402

IGN_CLASSES = ("attempted", "background", "unmatched", "uncertain")


def pick_threshold(thresholds, budget):
    for k, v in thresholds.items():
        if abs(float(k) - budget) < 1e-9:
            return float(v)
    raise KeyError(f"bütçe {budget} eşik dosyasında yok: {list(thresholds)}")


def window_flags(sc, cfg):
    """Pencere örnekleri için: (saldırısız ve ignore akışı çoğunlukta, saldırısız ve en az bir ignore akışı) maskeleri.
    Satır sırası train_detect.load_day ile aynı: (m_host, m_end) sıralı (evaluate_runs.drop_mask ile aynı kural)."""
    d = "cic-ids2017" if cfg["ds"] == "cic2017" else "cse-cic-ids2018"
    dom = np.zeros(len(sc), dtype=bool)
    anyi = np.zeros(len(sc), dtype=bool)
    for day, g in sc.groupby("day"):
        w = pq.read_table(ROOT / f"features/window/{d}/{cfg['sensor']}/{day}_W{cfg['W']}.parquet",
                          columns=["m_host", "m_end", "m_flows", "m_attack_n", "m_ignore_n"]).to_pandas()
        w = w.sort_values(["m_host", "m_end"], kind="mergesort").reset_index(drop=True)
        rows = g["row"].to_numpy()
        noatt = w["m_attack_n"].to_numpy() == 0
        ign = w["m_ignore_n"].to_numpy()
        dom[g.index] = (noatt & (ign > 0.5 * w["m_flows"].to_numpy()))[rows]
        anyi[g.index] = (noatt & (ign > 0))[rows]
    return dom, anyi


def breakdown(rd, budget, thr_file):
    cfg = json.loads((rd / "config.json").read_text())
    thr_src = json.loads((rd / thr_file).read_text()) if thr_file else json.loads((rd / "report.json").read_text())
    thr = pick_threshold(thr_src["thresholds"], budget)
    sc = pd.read_parquet(rd / "scores_test.parquet")
    sc = sc[np.isfinite(sc["score"])].reset_index(drop=True)
    eps = episodes_with_hosts(cfg["ds"], TEST_DAYS[(cfg["ds"], cfg["fold"])])
    hours = test_hours(sc)
    ev = alarm_events(sc, thr, cfg["refractory"])
    kinds = (classify_events(ev, eps) if len(ev) else pd.Series(dtype=object)).to_numpy()
    row = dict(run_id=rd.name, ds=cfg["ds"], fold=cfg["fold"], sensor=cfg["sensor"], context=cfg["context"], det=cfg["det"],
               seed=cfg["seed"], hours=hours, events=int(len(ev)), true=int((kinds == "true").sum()),
               false=int((kinds == "false").sum()), ignore=int((kinds == "ignore").sum()))
    cls = ev["cls"].astype(str).to_numpy() if len(ev) else np.array([], dtype=str)
    for c in IGN_CLASSES:
        row[f"ign_{c}"] = int(((kinds == "ignore") & (cls == c)).sum())
    row["false_igndom"] = row["false_anyign"] = np.nan
    if cfg["context"] == "window" and len(ev):
        dom, anyi = window_flags(sc, cfg)
        idx = ev["idx"].to_numpy(dtype=int)[kinds == "false"]
        row["false_igndom"] = int(dom[idx].sum())
        row["false_anyign"] = int(anyi[idx].sum())
    return row


def summarize(R):
    R = R.copy()
    R["kat"] = R["fold"]
    R["cfg"] = R["sensor"].str[:2] + "|" + R["context"].str[:4] + "|" + R["det"]
    R["fa_h"] = R["false"] / R["hours"]
    R["ign_h"] = R["ignore"] / R["hours"]
    for c in IGN_CLASSES:
        R[f"{c}_h"] = R[f"ign_{c}"] / R["hours"]
    R["fa_plus_ign_h"] = (R["false"] + R["ignore"]) / R["hours"]
    R["igndom_pay"] = R["false_igndom"] / R["false"].replace(0, np.nan)
    R["anyign_pay"] = R["false_anyign"] / R["false"].replace(0, np.nan)
    cols = ["fa_h", "ign_h", "attempted_h", "background_h", "unmatched_h", "uncertain_h", "fa_plus_ign_h", "igndom_pay", "anyign_pay"]
    return R.groupby(["kat", "cfg"])[cols].mean().round(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern", nargs="?", default="*_main")
    ap.add_argument("--budget", type=float, default=5.0)
    ap.add_argument("--thr-file", default="recal.json")
    ap.add_argument("--out", default="k65")
    a = ap.parse_args()
    od = ROOT / "results" / a.out
    od.mkdir(parents=True, exist_ok=True)
    runs = [pathlib.Path(p) for p in sorted(glob.glob(str(ROOT / "results/runs" / a.pattern)))]
    runs = [rd for rd in runs if (rd / "scores_test.parquet").exists()]
    print(f"*** KEŞİFSEL (K65 A3) *** {len(runs)} koşu, B={a.budget}, eşik={a.thr_file}", flush=True)
    rows, n_err = [], 0
    for k, rd in enumerate(runs, 1):
        t0 = time.time()
        try:
            rows.append(breakdown(rd, a.budget, a.thr_file))
            print(f"OK   [{k}/{len(runs)}] {rd.name} ({time.time() - t0:.0f} sn)", flush=True)
        except Exception as e:  # noqa: BLE001
            n_err += 1
            print(f"HATA [{k}/{len(runs)}] {rd.name}: {e!r}", flush=True)
    if not rows:
        return 1
    R = pd.DataFrame(rows)
    R.to_csv(od / "alarm_breakdown_runs.csv", index=False)
    T = summarize(R)
    T.to_csv(od / "alarm_breakdown.csv")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 200)
    print("\n== A3: B=%.0f kalibre eşikte alarm kırılımı (saat başına; tohum ortalaması) ==" % a.budget)
    print("fa_h: ana FA/saat · ign_h: ignore sınıfına düşen alarm olayı/saat (akışta FA'ya girmez) · *_h: sınıf kırılımı")
    print("igndom_pay / anyign_pay (yalnız pencere): yanlış alarmların ignore akışı çoğunlukta / en az bir ignore akışı olan "
          "saldırısız pencerelere düşen payı")
    print(T.to_string())
    print(f"\nBİTTİ: {len(runs) - n_err}/{len(runs)} -> {od}")
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
