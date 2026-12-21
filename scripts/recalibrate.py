#!/usr/bin/env python3
"""K55: eşiklerin DÜZELTİLMİŞ doğrulama süresiyle yeniden kalibrasyonu (yeniden eğitim yok; scores_val.parquet'ten).

Hata: train_detect.val_hours doğrulama süresini epoch'a hizalı 30 dk kutularını sayarak hesaplıyordu; blok ızgarası (K40)
epoch'a hizalı olmadığı için süre çoğu koşuda ~2 kat fazla çıkıyor, eşik plandaki B yerine ~2 x B'ye göre ayarlanıyordu.
Düzeltme plan §7'deki tanımı (doğrulamada saatte B alarm olayı) doğru uygular: yltez.evaluate.val_hours.
K72 (21 Ara): val_hours yarım bloktan kısa kırıntı 'blokları' saymaz (akışta eğitim günü başına bir fazla blok sayılıyordu);
varsayılan artık K72; üzerine yazılan K55 dosyası recal_k55.json / recal_h100_k55.json olarak saklanır.
Her koşu dizinine recal.json yazar (report.json'a dokunmaz): thresholds, val_hours (yeni/eski), val_events_per_hour.
Kullanım: .venv/bin/python -u -I scripts/recalibrate.py ['*_main'] [--skip-done]
"""
import argparse
import glob
import json
import os
import pathlib
import shutil
import sys
import time

import pandas as pd

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from yltez.evaluate import alarm_events, calibrate_threshold, val_blocks, val_hours, validation_support  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern", nargs="?", default="*")
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--per100", type=float, default=None,
                    help="duyarlılık 7: bütçe 100 iç host başına (B_ağ = per100 × B/5 × host/100); çıktı recal_h100.json")
    ap.add_argument("--k72", action="store_true",
                    help="K72: gözlenen süresi yarım bloktan kısa doğrulama 'bloklarını' saymadan kalibre et -> recal_k72.json")
    a = ap.parse_args()
    runs = [pathlib.Path(p) for p in sorted(glob.glob(str(ROOT / "results/runs" / a.pattern)))]
    runs = [r for r in runs if (r / "scores_val.parquet").exists() and (r / "report.json").exists()]
    print(f"{len(runs)} koşu", flush=True)
    rows, n_err = [], 0
    for k, rd in enumerate(runs, 1):
        t0 = time.time()
        try:
            out = rd / ("recal_h100.json" if a.per100 else ("recal_k72.json" if a.k72 else "recal.json"))
            if a.skip_done and out.exists():
                if a.per100 or a.k72:
                    print(f"ATLA [{k}/{len(runs)}] {rd.name}", flush=True)
                    continue
                r = json.loads(out.read_text())
            else:
                cfg = json.loads((rd / "config.json").read_text())
                rep = json.loads((rd / "report.json").read_text())
                v = pd.read_parquet(rd / "scores_val.parquet")
                v["h2"] = v["h2"].where(v["h2"].notna(), None)
                refr = float(cfg.get("refractory", 300.0))
                Wv = float(cfg.get("W", 300))
                per_s = 1800.0 - (Wv if cfg["context"] == "window" else 0.0)
                v_all = v
                v, h_new, sup = validation_support(v_all, cfg["context"], Wv)  # K73: kayıtlar ve süre aynı destekten
                if a.k72:  # K88: gerçek K72 (karşılaştırma için): düzeltilmiş süre, FİLTRELENMEMİŞ kayıtlar
                    v = v_all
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
                    bak = rd / "recal_h100_k55.json"
                    if out.exists() and not bak.exists() and json.loads(out.read_text()).get("definition") not in ("K72", "K73"):
                        shutil.copy2(out, bak)
                    out.write_text(json.dumps(dict(run_id=rep["run_id"], definition="K73", per100=a.per100, n_hosts=n_hosts, scale=scale,
                                                   val_hours=h_new, thresholds=thr, val_events_per_hour=ev), indent=1))
                    print(f"OK   [{k}/{len(runs)}] {rd.name} host={n_hosts} B5 -> {5 * scale:.2f}/sa", flush=True)
                    continue
                if a.k72:
                    bp = rd / ("recal_k55.json" if (rd / "recal_k55.json").exists() else "recal.json")
                    base = json.loads(bp.read_text())
                    if base.get("definition") in ("K72", "K73"):  # K91: K73 dosyası K55 referansı sanılmasın
                        raise RuntimeError(f"K55 referansı yok ({bp.name} = {base.get('definition')})")
                    blks = val_blocks(v_all)
                    short = [b for b in blks if b[2] - b[1] < 0.5 * per_s]
                    r = dict(run_id=rep["run_id"], val_hours=h_new, val_hours_k55=base["val_hours"], thresholds=thr,
                             thresholds_k55=base["thresholds"], val_events_per_hour=ev, n_blocks=len(blks),
                             short_blocks=[dict(day=str(d), span_s=e - s_, n=n_) for d, s_, e, n_ in short])
                    out.write_text(json.dumps(r, indent=1))
                    rows.append(dict(run_id=r["run_id"], h_k55=base["val_hours"], h_k72=h_new, n_blocks=len(blks),
                                     n_short=len(short), short_n_samples=sum(b[3] for b in short),
                                     thr5_k55=base["thresholds"]["5.0"], thr5_k72=thr["5.0"]))
                    print(f"OK   [{k}/{len(runs)}] {rd.name} süre {base['val_hours']} -> {h_new:.3f} sa; kısa blok {len(short)}", flush=True)
                    continue
                old_ev5 = len(alarm_events(v, float(rep["thresholds"]["5.0"]), refr)) / h_new  # aynı (K73) destek
                r = dict(run_id=rep["run_id"], definition="K73", support=sup, val_hours=h_new, val_hours_old=rep["val_hours"], thresholds=thr,
                         thresholds_old=rep["thresholds"], val_events_per_hour=ev, old_thr5_true_val_rate=old_ev5)
                bak = rd / "recal_k55.json"
                if out.exists() and not bak.exists() and json.loads(out.read_text()).get("definition") not in ("K72", "K73"):
                    shutil.copy2(out, bak)                       # K55 eşikleri arşivde kalır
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
    if rows and a.k72:
        d = pd.DataFrame(rows)
        d.to_csv(ROOT / "results/recal_table_k72.csv", index=False)
        print(d.assign(ctx=d["run_id"].str.contains("_flow_").map({True: "flow", False: "window"}))
              .groupby("ctx")[["h_k55", "h_k72", "n_short", "short_n_samples"]].describe().T.round(3).to_string())
        print(f"BİTTİ: {len(runs) - n_err}/{len(runs)} -> /data/results/recal_table_k72.csv", flush=True)
        return 0 if n_err == 0 else 1
    if rows:
        d = pd.DataFrame(rows)
        slug = "".join(ch if ch.isalnum() else "_" for ch in a.pattern).strip("_") or "all"
        d.to_csv(ROOT / f"results/recal_table_{slug}.csv", index=False)  # K80: desen başına ayrı tablo
        print(f"\nsüre oranı (eski/yeni): medyan {d['ratio'].median()}, min {d['ratio'].min()}, maks {d['ratio'].max()}; "
              f"eski B=5 eşiğinin gerçek doğrulama oranı: medyan {d['old_thr5_val_rate'].median()}/sa")
    print(f"BİTTİ: {len(runs) - n_err}/{len(runs)} -> /data/results/recal_table_<desen>.csv", flush=True)
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
