#!/usr/bin/env python3
"""K55: eşiklerin DÜZELTİLMİŞ doğrulama süresiyle yeniden kalibrasyonu (yeniden eğitim yok; scores_val.parquet'ten).

Hata: train_detect.val_hours doğrulama süresini epoch'a hizalı 30 dk kutularını sayarak hesaplıyordu; blok ızgarası (K40)
epoch'a hizalı olmadığı için süre çoğu koşuda ~2 kat fazla çıkıyor, eşik plandaki B yerine ~2 x B'ye göre ayarlanıyordu.
Düzeltme plan §7'deki tanımı (doğrulamada saatte B alarm olayı) doğru uygular: yltez.evaluate.val_hours.
Her koşu dizinine recal.json yazar (report.json'a dokunmaz): thresholds, val_hours (yeni/eski), val_events_per_hour.
Kullanım: .venv/bin/python -u -I scripts/recalibrate.py ['*_main'] [--skip-done]
"""
import argparse
import glob
import json
import os
import pathlib
import sys
import time

import pandas as pd

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from yltez.evaluate import alarm_events, calibrate_threshold, val_hours  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern", nargs="?", default="*")
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--per100", type=float, default=None,
                    help="duyarlılık 7: bütçe 100 iç host başına (B_ağ = per100 × B/5 × host/100); çıktı recal_h100.json")
    a = ap.parse_args()
    runs = [pathlib.Path(p) for p in sorted(glob.glob(str(ROOT / "results/runs" / a.pattern)))]
    runs = [r for r in runs if (r / "scores_val.parquet").exists() and (r / "report.json").exists()]
    print(f"{len(runs)} koşu", flush=True)
    rows, n_err = [], 0
    for k, rd in enumerate(runs, 1):
        t0 = time.time()
        try:
            out = rd / ("recal_h100.json" if a.per100 else "recal.json")
            if a.skip_done and out.exists():
                if a.per100:
                    print(f"ATLA [{k}/{len(runs)}] {rd.name}", flush=True)
                    continue
                r = json.loads(out.read_text())
            else:
                cfg = json.loads((rd / "config.json").read_text())
                rep = json.loads((rd / "report.json").read_text())
                v = pd.read_parquet(rd / "scores_val.parquet")
                v["h2"] = v["h2"].where(v["h2"].notna(), None)
                refr = float(cfg.get("refractory", 300.0))
                h_new = val_hours(v, cfg["context"], float(cfg.get("W", 300)))
                thr, ev = {}, {}
                scale = 1.0
                if a.per100:  # ağ büyüklüğü: test günlerinde görülen iç host sayısı (etiket kullanılmaz)
                    t = pd.read_parquet(rd / "scores_test.parquet", columns=["h1", "h2"])
                    n_hosts = len(set(t["h1"].dropna()) | set(t["h2"].dropna()))
                    scale = a.per100 / 5.0 * n_hosts / 100.0
                for b in cfg.get("budgets", [1.0, 5.0, 20.0]):
                    th = calibrate_threshold(v, budget=float(b) * scale, hours=h_new, refractory=refr)
                    thr[str(float(b))] = th
                    ev[str(float(b))] = len(alarm_events(v, th, refr)) / h_new
                if a.per100:
                    out.write_text(json.dumps(dict(run_id=rep["run_id"], per100=a.per100, n_hosts=n_hosts, scale=scale,
                                                   val_hours=h_new, thresholds=thr, val_events_per_hour=ev), indent=1))
                    print(f"OK   [{k}/{len(runs)}] {rd.name} host={n_hosts} B5 -> {5 * scale:.2f}/sa", flush=True)
                    continue
                old_ev5 = len(alarm_events(v, float(rep["thresholds"]["5.0"]), refr)) / h_new
                r = dict(run_id=rep["run_id"], val_hours=h_new, val_hours_old=rep["val_hours"], thresholds=thr,
                         thresholds_old=rep["thresholds"], val_events_per_hour=ev, old_thr5_true_val_rate=old_ev5)
                out.write_text(json.dumps(r, indent=1))
            rows.append(dict(run_id=r["run_id"], h_old=r["val_hours_old"], h_new=round(r["val_hours"], 3),
                             ratio=round(r["val_hours_old"] / r["val_hours"], 2), old_thr5_val_rate=round(r["old_thr5_true_val_rate"], 2),
                             new_B5=round(r["val_events_per_hour"]["5.0"], 2)))
            x = rows[-1]
            print(f"OK   [{k}/{len(runs)}] {rd.name} süre {x['h_old']} -> {x['h_new']} sa (x{x['ratio']}); eski eşiğin gerçek "
                  f"doğrulama oranı {x['old_thr5_val_rate']}/sa; yeni {x['new_B5']}/sa ({time.time() - t0:.0f} sn)", flush=True)
        except Exception as e:  # noqa: BLE001
            n_err += 1
            print(f"HATA [{k}/{len(runs)}] {rd.name}: {e!r}", flush=True)
    if rows:
        d = pd.DataFrame(rows)
        d.to_csv(ROOT / "results/recal_table.csv", index=False)
        print(f"\nsüre oranı (eski/yeni): medyan {d['ratio'].median()}, min {d['ratio'].min()}, maks {d['ratio'].max()}; "
              f"eski B=5 eşiğinin gerçek doğrulama oranı: medyan {d['old_thr5_val_rate'].median()}/sa")
    print(f"BİTTİ: {len(runs) - n_err}/{len(runs)} -> /data/results/recal_table.csv", flush=True)
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
