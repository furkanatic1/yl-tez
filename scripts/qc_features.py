#!/usr/bin/env python3
"""F4-4: öznitelik kalite kontrolü.

1) Sızıntı / doğruluk testi: rastgele pencere satırları (W60, W300) için w_out_n ve w_in_n akış tablosundan
   BAĞIMSIZ olarak yeniden sayılır: dışa verme anı ∈ (pencere sonu - W, pencere sonu]. Fark 0 olmalı.
   Bağımsız sayım sadece (sonu - W, sonu] aralığını kullandığı için eşitlik, gelecekteki akışların sayılmadığını da gösterir.
2) Dağılım: akış (örneklem) ve pencere (W300) öznitelikleri için NaN oranı, sıfır oranı, p1/p50/p99, farklı değer
   sayısı; sabit (<= 1 farklı değer) ve neredeyse boş (> %95 NaN) sütunlar işaretlenir.
Çıktı: /data/interim/qc/features_<veri seti>_<sensör>_<gün>.json  ve  /data/interim/qc/feature_dist.csv (birikimli)
Kullanım: uv run python -I scripts/qc_features.py <cic2017|cic2018> <zeek|nfstream> <gün> [--n 300]
"""
import argparse
import ipaddress
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
NETS = {"cic2017": ipaddress.ip_network("192.168.10.0/24"), "cic2018": ipaddress.ip_network("172.31.64.0/18")}


def inside(ips, net):
    m = {}
    for ip in ips:
        try:
            a = ipaddress.ip_address(ip)
            m[ip] = a.version == 4 and a in net
        except ValueError:
            m[ip] = False
    return m


def dist(df, prefix_ok, tag, ds, sensor, day):
    rows = []
    for c in df.columns:
        if not c.startswith(prefix_ok):
            continue
        s = pd.to_numeric(df[c], errors="coerce").astype(float)
        nn = s.dropna()
        rows.append(dict(table=tag, ds=ds, sensor=sensor, day=day, col=c, nan=round(float(s.isna().mean()), 4),
                         zero=round(float((nn == 0).mean()) if len(nn) else np.nan, 4),
                         p1=float(nn.quantile(.01)) if len(nn) else np.nan, p50=float(nn.median()) if len(nn) else np.nan,
                         p99=float(nn.quantile(.99)) if len(nn) else np.nan, nuniq=int(nn.nunique())))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds", choices=["cic2017", "cic2018"])
    ap.add_argument("sensor", choices=["zeek", "nfstream"])
    ap.add_argument("day")
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    d = "cic-ids2017" if a.ds == "cic2017" else "cse-cic-ids2018"
    rng = np.random.default_rng(42)
    fl = pq.read_table(ROOT / f"features/flow/{d}/{a.sensor}/{a.day}.parquet").to_pandas()
    use = fl[(fl["m_kind"] == "final") & fl["m_keep"] & (fl["m_cls"] != "excluded_file")]
    imap = inside(pd.unique(pd.concat([use["m_a"], use["m_b"]])), NETS[a.ds])
    ia, ib = use["m_a"].map(imap).values, use["m_b"].map(imap).values
    out_t = use.loc[ia, ["m_a", "m_t_export"]].rename(columns={"m_a": "h"})
    in_t = use.loc[ib, ["m_b", "m_t_export"]].rename(columns={"m_b": "h"})
    og, ig = dict(tuple(out_t.groupby("h")["m_t_export"])), dict(tuple(in_t.groupby("h")["m_t_export"]))
    rep = dict(ds=a.ds, sensor=a.sensor, day=a.day, leak={})
    for W in (60, 300):
        w = pd.read_parquet(ROOT / f"features/window/{d}/{a.sensor}/{a.day}_W{W}.parquet",
                            columns=["m_host", "m_end", "w_out_n", "w_in_n", "m_flows"])
        cand = w[w["m_flows"] > 0]
        smp = cand.iloc[rng.choice(len(cand), size=min(a.n, len(cand)), replace=False)]
        bad = 0
        for r in smp.itertuples():
            o = og.get(r.m_host, pd.Series(dtype=float)).to_numpy()
            i = ig.get(r.m_host, pd.Series(dtype=float)).to_numpy()
            on = int(((o > r.m_end - W) & (o <= r.m_end)).sum())
            inn = int(((i > r.m_end - W) & (i <= r.m_end)).sum())
            bad += int(on != r.w_out_n or inn != r.w_in_n)
        rep["leak"][f"W{W}"] = dict(sampled=int(len(smp)), mismatches=int(bad))
    rows = dist(fl.sample(n=min(200_000, len(fl)), random_state=1), "f_", "flow", a.ds, a.sensor, a.day)
    w3 = pd.read_parquet(ROOT / f"features/window/{d}/{a.sensor}/{a.day}_W300.parquet")
    rows += dist(w3, "w_", "window300", a.ds, a.sensor, a.day)
    bp = ROOT / f"features/beacon/{d}/{a.sensor}/{a.day}.parquet"
    if bp.exists():
        rows += dist(pd.read_parquet(bp), "b_", "beacon", a.ds, a.sensor, a.day)
    D = pd.DataFrame(rows)
    rep["constant_cols"] = D.loc[D["nuniq"] <= 1, ["table", "col"]].values.tolist()
    rep["mostly_nan_cols"] = D.loc[D["nan"] > 0.95, ["table", "col", "nan"]].values.tolist()
    qc = ROOT / "interim/qc"
    qc.mkdir(parents=True, exist_ok=True)
    (qc / f"features_{a.ds}_{a.sensor}_{a.day}.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    csv = qc / "feature_dist.csv"
    D.to_csv(csv, mode="a", header=not csv.exists(), index=False)
    print(json.dumps(dict(ds=a.ds, sensor=a.sensor, day=a.day, leak=rep["leak"], n_const=len(rep["constant_cols"]),
                          n_mostly_nan=len(rep["mostly_nan_cols"])), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
