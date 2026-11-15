#!/usr/bin/env python3
"""AS4 maliyet tablosu (plan §8.3; betimsel): ana koşuların report.json'larından eğitim süresi, doğrulama skorlama hızı,
test süresi, tepe RAM, epoch. Veri seti/kat × yapılandırma, tohum ortalaması.
Kullanım: .venv/bin/python -I scripts/cost_table.py  -> /data/results/stats2/cost_table.csv
"""
import glob
import json
import os
import pathlib

import pandas as pd

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
rows = []
for f in sorted(glob.glob(str(ROOT / "results/runs/*_main/report.json"))):
    r = json.loads(pathlib.Path(f).read_text())
    c = json.loads((pathlib.Path(f).parent / "config.json").read_text())
    rows.append(dict(kat=c["fold"], cfg=f"{c['sensor'][:2]}|{c['context'][:4]}|{c['det']}", train_n=r["train_n"], d=r["d_features"],
                     fit_dk=r["t_fit_s"] / 60, val_skor_ornek_sn=r.get("score_val_per_s"), test_dk=r.get("t_test_s", float("nan")) / 60,
                     ram_gb=r.get("peak_rss_mb_total", r["peak_rss_mb"]) / 1024, epoch=r.get("epochs_run")))
d = pd.DataFrame(rows)
t = d.groupby(["kat", "cfg"]).mean(numeric_only=True).round(2)
(ROOT / "results/stats2").mkdir(parents=True, exist_ok=True)
t.to_csv(ROOT / "results/stats2/cost_table.csv")
pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 100)
print(f"{len(d)} koşu\n== AS4 maliyet (tohum ortalaması; fit/test dk, RAM GB, doğrulama skorlama örnek/sn) ==")
print(t.to_string())
