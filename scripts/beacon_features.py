#!/usr/bin/env python3
"""F4 adım 3: beacon (periyodiklik) öznitelikleri (K24).

Çift: (iç host = başlatan, hedef IP, hedef port, protokol). Olay = akış başlangıcı (m_t_start); bir olay ancak
dışa verildiği dakikadan itibaren bilinir (m_t_export; nedensel, K35).
Her olay j anında, çiftin son 3600 sn'deki olaylarından (en fazla son 64) bağlantılar arası süreler (IAT):
  med = medyan(IAT), mad = medyan(|IAT - med|), score = 1 - min(1, mad/med), cv = std/ortalama
  Geçerlilik: olay sayısı >= 5 ve med >= 10 sn (saniye altı "sohbet" trafiği beacon sayılmaz).
Değer, olayın dışa verildiği dakikadan bir sonraki olaya kadar (en fazla 60 dk) geçerlidir.
Host-dakika başına öznitelikler (b_ öneki; pencere uzunluğundan bağımsız, model aşamasında pencere satırlarına eklenir):
  b_best_score, b_best_med_iat, b_best_cv, b_best_n   (en periyodik çift; skor < 0.5 ise tutulmaz)
  b_n_periodic                                         (skor >= 0.8 olan etkin çift sayısı)
Hiç aday yoksa b_best_score = 0, diğerleri NaN (model aşamasında eksik değer göstergesiyle).
Kullanım: uv run python -I scripts/beacon_features.py <cic2017|cic2018> <zeek|nfstream> <gün>
Çıktı: /data/features/beacon/<veri seti>/<sensör>/<gün>.parquet (m_host, m_end, b_*)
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
HIST, MAXEV, MINN, MINMED, KEEP, PERIODIC, HOLD = 3600.0, 64, 5, 10.0, 0.5, 0.8, 60


def pair_stats(ts, tb):
    """ts: başlangıç zamanları (sıralı), tb: geçerlilik dakikaları. Her olay için (score, med, cv, n) ya da NaN."""
    n = len(ts)
    out = np.full((n, 4), np.nan)
    lo = 0
    for j in range(n):
        while ts[j] - ts[lo] > HIST:
            lo += 1
        s = max(lo, j - MAXEV + 1)
        w = ts[s:j + 1]
        if len(w) < MINN:
            continue
        d = np.diff(w)
        med = np.median(d)
        if med < MINMED:
            continue
        mad = np.median(np.abs(d - med))
        m = d.mean()
        out[j] = (1.0 - min(1.0, mad / med), med, d.std() / m if m > 0 else np.nan, len(w))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds", choices=["cic2017", "cic2018"])
    ap.add_argument("sensor", choices=["zeek", "nfstream"])
    ap.add_argument("day")
    a = ap.parse_args()
    d = "cic-ids2017" if a.ds == "cic2017" else "cse-cic-ids2018"
    p = ROOT / f"features/flow/{d}/{a.sensor}/{a.day}.parquet"
    x = pq.read_table(p, columns=["m_kind", "m_keep", "m_cls", "m_a", "m_b", "m_dport", "m_t_start", "m_t_export", "c_proto"]).to_pandas()
    x = x[(x["m_kind"] == "final") & x["m_keep"] & (x["m_cls"] != "excluded_file")]
    net = NETS[a.ds]
    ips = pd.unique(x["m_a"])
    inside = {}
    for ip in ips:
        try:
            ad = ipaddress.ip_address(ip)
            inside[ip] = ad.version == 4 and ad in net
        except ValueError:
            inside[ip] = False
    x = x[x["m_a"].map(inside).values]
    key = ["m_a", "m_b", "m_dport", "c_proto"]
    cnt = x.groupby(key)["m_t_start"].transform("size")
    x = x[cnt >= MINN].sort_values(key + ["m_t_start"])
    x["tb"] = np.ceil(x["m_t_export"] / 60.0).astype("int64")
    segs = []
    for (h, *_), g in x.groupby(key, sort=False):
        ts, tb = g["m_t_start"].to_numpy(), g["tb"].to_numpy()
        if np.median(np.diff(ts)) < MINMED / 2:   # hızlı ön eleme: çiftin genel IAT'si çok küçük
            continue
        st = pair_stats(ts, tb)
        ok = st[:, 0] >= KEEP
        if not ok.any():
            continue
        start = tb
        nxt = np.append(tb[1:], tb[-1] + HOLD)
        end = np.minimum(nxt, tb + HOLD)          # [start, end) dakika
        idx = np.where(ok & (end > start))[0]
        if len(idx):
            segs.append(pd.DataFrame({"host": h, "s": start[idx], "e": end[idx], "score": st[idx, 0], "med": st[idx, 1],
                                      "cv": st[idx, 2], "n": st[idx, 3]}))
    od = ROOT / f"features/beacon/{d}/{a.sensor}"
    od.mkdir(parents=True, exist_ok=True)
    if segs:
        S = pd.concat(segs, ignore_index=True)
        L = (S["e"] - S["s"]).to_numpy()
        E = S.loc[S.index.repeat(L)].copy()
        E["b"] = E["s"].to_numpy() + np.concatenate([np.arange(k) for k in L])
        E["per"] = (E["score"] >= PERIODIC).astype(int)
        E = E.sort_values(["host", "b", "score"], ascending=[True, True, False])
        best = E.drop_duplicates(["host", "b"])[["host", "b", "score", "med", "cv", "n"]]
        nper = E.groupby(["host", "b"])["per"].sum().rename("b_n_periodic").reset_index()
        out = best.merge(nper, on=["host", "b"]).rename(columns={"host": "m_host", "score": "b_best_score",
                                                                  "med": "b_best_med_iat", "cv": "b_best_cv", "n": "b_best_n"})
        out.insert(1, "m_end", out.pop("b").astype("int64") * 60)
    else:
        out = pd.DataFrame(columns=["m_host", "m_end", "b_best_score", "b_best_med_iat", "b_best_cv", "b_best_n", "b_n_periodic"])
    out.to_parquet(od / f"{a.day}.parquet", index=False)
    rep = dict(ds=a.ds, sensor=a.sensor, day=a.day, candidate_pairs=int(x.groupby(key).ngroups) if len(x) else 0,
               host_minutes=int(len(out)), hosts=int(out["m_host"].nunique()) if len(out) else 0,
               periodic_host_minutes=int((out["b_n_periodic"] > 0).sum()) if len(out) else 0,
               top_hosts=out.groupby("m_host")["b_best_score"].mean().sort_values(ascending=False).head(10).round(3).to_dict()
               if len(out) else {})
    (od / f"{a.day}.report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps(rep, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
