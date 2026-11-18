#!/usr/bin/env python3
"""xcal kalibrasyon süresi denetimi (K59 dersi): train_detect cal bloğu süreyi gün başına (max − min) ile hesaplıyor.
'cal' satırları saldırı aralıkları ± güvenlik payı dışlandığı için zaman ekseninde boşluklu olabilir → (max − min)
süreyi şişirir, eşik B'den gevşek kalibre olur. Model gerektirmez: bölme dosyası + zaman sütunundan süreleri
karşılaştırır ve koşuların cal.json'undaki süreyi gösterir.
Kullanım: .venv/bin/python -I scripts/check_cal_hours.py
"""
import glob
import json
import os
import pathlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
DAY = "Thursday-01-03-2018"
D = "cse-cic-ids2018"


def hours(t):
    t = np.asarray(t, float)
    t = t[np.isfinite(t)]
    span = (t.max() - t.min()) / 3600.0
    distinct = np.unique(np.floor(t / 60.0)).size / 60.0
    q = (np.quantile(t, 0.999) - np.quantile(t, 0.001)) / 3600.0
    return span, q, distinct


def main():
    print(f"{'sensör':9s} {'bağlam':7s} {'n_cal':>9s} {'max−min':>8s} {'%0,1–99,9':>10s} {'farklı dk':>10s} {'oran':>6s}  cal.json saat")
    for s in ("zeek", "nfstream"):
        sp_dir = ROOT / f"splits/cic2018/xcal/{s}"
        for ctx in ("flow", "window"):
            if ctx == "flow":
                f = pq.read_table(ROOT / f"features/flow/{D}/{s}/{DAY}.parquet", columns=["m_t_export", "m_keep", "m_cls"]).to_pandas()
                sp = pd.read_parquet(sp_dir / f"{DAY}_flow.parquet")["split"].to_numpy()
                m = f["m_keep"].to_numpy() & (f["m_cls"].to_numpy() != "excluded_file") & (sp == "cal")
                t = f["m_t_export"].to_numpy(float)[m]
                pat = f"cic2018_xcal_{s}_flow_*_xcal"
            else:
                w = pq.read_table(ROOT / f"features/window/{D}/{s}/{DAY}_W300.parquet", columns=["m_end"]).to_pandas()
                sp = pd.read_parquet(sp_dir / f"{DAY}_W300.parquet")["split"].to_numpy()
                t = w["m_end"].astype(float).to_numpy()[sp == "cal"]
                pat = f"cic2018_xcal_{s}_W300*_xcal"
            span, q, distinct = hours(t)
            cj = sorted({round(json.loads(pathlib.Path(p).read_text())["hours"], 2)
                         for p in glob.glob(str(ROOT / "results/runs" / pat / "cal.json"))})
            print(f"{s:9s} {ctx:7s} {len(t):9d} {span:8.2f} {q:10.2f} {distinct:10.2f} {span / distinct:6.2f}  {cj}")
    e = pd.read_parquet(ROOT / "labels/episodes/episodes_cic2018_d900.parquet")
    e = e[e["day"] == DAY]
    for r in e.itertuples():
        print(f"epizod {r.group}: {pd.to_datetime(r.start, unit='s')} – {pd.to_datetime(r.end, unit='s')} UTC ({(r.end - r.start) / 60:.0f} dk)")


if __name__ == "__main__":
    main()
