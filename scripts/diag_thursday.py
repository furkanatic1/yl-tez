#!/usr/bin/env python3
"""Teşhis (keşifsel; §5.13): 2018 Perşembe (fold1 testi) yüksek yanlış alarm — "yakalama başlangıcı artefaktı" hipotezi.
Kalibre (K55) B=5 eşiğinde yanlış alarm olaylarının (a) yakalama başlangıcından itibaren saate göre dağılımı,
(b) akış koşularında tetikleyen akışların Zeek bağlantı durumu / SYN'siz (yarım) bağlantı payı, tüm akışlarla karşılaştırmalı.
Karşılaştırma için aynı yapılandırmanın Cuma (fold2) koşusu da verilir. Salt okuma.
Kullanım: .venv/bin/python -I scripts/diag_thursday.py
"""
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from yltez.evaluate import alarm_events, classify_events  # noqa: E402
from yltez.episodes_hosts import episodes_with_hosts  # noqa: E402

DAY = {"fold1": "Thursday-01-03-2018", "fold2": "Friday-02-03-2018"}
for cfg in ("zeek_flow_ecod", "zeek_flow_maxz", "zeek_flow_if", "zeek_W300_ae", "nfstream_flow_ecod"):
    for fold in ("fold1", "fold2"):
        rd = ROOT / f"results/runs/cic2018_{fold}_{cfg}_s11_main"
        if not rd.exists():
            continue
        thr = json.loads((rd / "recal.json").read_text())["thresholds"]["5.0"]
        sc = pd.read_parquet(rd / "scores_test.parquet")
        sc = sc[np.isfinite(sc["score"])]
        eps = episodes_with_hosts("cic2018", [DAY[fold]])
        ev = alarm_events(sc[sc["score"] >= thr], thr, 300.0)
        k = classify_events(ev, eps).to_numpy()
        f = ev[k == "false"]
        t0 = sc["t"].min()
        hrs = ((f["t"] - t0) // 3600).astype(int).value_counts().sort_index()
        print(f"== {fold} {cfg}: yakalama {pd.to_datetime(t0, unit='s'):%H:%M} – {pd.to_datetime(sc['t'].max(), unit='s'):%H:%M}, "
              f"yanlış alarm {len(f)}; saat dilimine göre (başlangıçtan): { {int(a): int(b) for a, b in hrs.items()} }")
        if "_flow_" in cfg and cfg.startswith("zeek"):
            ff = pq.read_table(ROOT / f"features/flow/cse-cic-ids2018/zeek/{DAY[fold]}.parquet",
                               columns=["c_conn_state", "f_h_oS", "f_duration", "m_kind"]).to_pandas()
            rows = sc.loc[f["idx"].to_numpy(), "row"].to_numpy()
            fa, al = ff.iloc[rows], ff.iloc[sc["row"].to_numpy()]
            share = lambda d: dict(synsiz=round(float((d["f_h_oS"] == 0).mean()), 3),  # noqa: E731
                                   ara_kayit=round(float((d["m_kind"] == "snapshot").mean()), 3),
                                   durum=d["c_conn_state"].value_counts(normalize=True).head(4).round(3).to_dict())
            first_h = (sc.loc[f["idx"].to_numpy(), "t"].to_numpy() - t0) < 3600
            print(f"   yanlış alarm akışları: {share(fa)} | ilk saatte: {first_h.mean():.2f}")
            print(f"   bütün test akışları  : {share(al)}")
