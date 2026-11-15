#!/usr/bin/env python3
"""K56 keşifsel duyarlılık: bağlam hafızası payı. Pencere bağlamında beacon öznitelikleri 60 dk geriye baktığı için
saldırı bittikten sonraki ~60 dk'da da alarm üretilebiliyor; bu alarmlar epizod host'unda saldırı trafiğinin hâlâ girdi
penceresinde olmasından kaynaklanır. Burada yanlış alarm sayımı iki şekilde yapılır: tail = 0 (ana) ve tail = 3600 sn
(pencere bağlamı; akışta 0). TTD değişmez. Eşikler: recal.json (K55).
Kullanım: .venv/bin/python -u -I scripts/tail_sens.py ['*_main']
Çıktı: /data/results/stats3/tail_sens.csv (K59 sonrası) + ekrana kat × yapılandırma tablosu.
"""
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
from yltez.evaluate import alarm_events, classify_events  # noqa: E402
from yltez.episodes_hosts import episodes_with_hosts  # noqa: E402
from evaluate_runs import TEST_DAYS, test_hours  # noqa: E402

TAIL = 3600.0


def main():
    pat = sys.argv[1] if len(sys.argv) > 1 else "*_main"
    runs = [pathlib.Path(p) for p in sorted(glob.glob(str(ROOT / "results/runs" / pat)))]
    runs = [r for r in runs if (r / "scores_test.parquet").exists() and (r / "recal.json").exists()]
    eps_cache, rows = {}, []
    print(f"{len(runs)} koşu", flush=True)
    for k, rd in enumerate(runs, 1):
        cfg = json.loads((rd / "config.json").read_text())
        key = (cfg["ds"], cfg["fold"])
        if key not in eps_cache:
            eps_cache[key] = episodes_with_hosts(cfg["ds"], TEST_DAYS[key])
        eps = eps_cache[key]
        thr = json.loads((rd / "recal.json").read_text())["thresholds"]["5.0"]
        sc = pd.read_parquet(rd / "scores_test.parquet")
        sc = sc[np.isfinite(sc["score"])]
        hours = test_hours(sc)
        ev = alarm_events(sc[sc["score"] >= thr], thr, float(cfg.get("refractory", 300.0)))
        tail = TAIL if cfg["context"] == "window" else 0.0
        f0 = (classify_events(ev, eps) == "false").sum() if len(ev) else 0
        f1 = (classify_events(ev, eps, tail=tail) == "false").sum() if len(ev) else 0
        rows.append(dict(run_id=rd.name, kat=cfg["fold"], cfg=f"{cfg['sensor'][:2]}|{cfg['context'][:4]}|{cfg['det']}",
                         fa=f0 / hours, fa_tail=f1 / hours, tail_share=(f0 - f1) / f0 if f0 else 0.0))
        print(f"[{k}/{len(runs)}] {rd.name} FA {f0 / hours:.1f} -> {f1 / hours:.1f}/sa", flush=True)
    d = pd.DataFrame(rows)
    od = ROOT / "results/stats3"
    od.mkdir(parents=True, exist_ok=True)
    d.to_csv(od / "tail_sens.csv", index=False)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 200)
    print("\n== Yanlış alarm/saat (B=5 hedef): ana / bağlam hafızası payıyla (pencere +60 dk) ==")
    print(d.groupby(["kat", "cfg"])[["fa", "fa_tail", "tail_share"]].mean().round(2).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
