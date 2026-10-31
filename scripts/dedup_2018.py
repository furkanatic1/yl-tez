#!/usr/bin/env python3
"""CSE-CIC-IDS2018 makineler arası çift kayıt tekilleştirmesi (K29).

Aynı akış birden fazla makine kaydında (src_file) görünebilir (ör. iç tarama hem tarayanın hem hedefin kaydında).
Küme: yönsüz 5-tuple aynı ve başlangıç zamanları arasında <= TOL sn (sıralı tarama ile zincirlenir).
Kümede birden fazla dosya varsa TEK dosya seçilir, diğer dosyaların satırları atılır:
  tercih 2: dosyanın sahibi akışın başlatanı (orig/src) · 1: dosyanın sahibi hedef · 0: diğer; eşitlikte dosya adı.
Aynı dosyadaki satırlara dokunulmaz.
Çıktı: /data/labels/final/cse-cic-ids2018/<sensör>/<gün>.dedup.parquet  (sid, keep, cluster_files)
       + rapor: atılan satırlar, son sınıflara göre (finalize_labels çıktısı varsa)
Kullanım: uv run python -I scripts/dedup_2018.py <zeek|nfstream> <gün> [--tol 1.0]
"""
import argparse
import json
import os
import pathlib
import re
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
IP_RE = re.compile(r"(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sensor", choices=["zeek", "nfstream"])
    ap.add_argument("day")
    ap.add_argument("--tol", type=float, default=1.0)
    a = ap.parse_args()
    if a.sensor == "zeek":
        p = ROOT / f"interim/zeek/cse-cic-ids2018/{a.day}/parquet/conn.parquet"
        x = pq.read_table(p, columns=["ts", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p", "proto", "src_file"]).to_pandas()
        x.columns = ["t", "a", "ap", "b", "bp", "proto", "src_file"]
        x["proto"] = x["proto"].astype(str)
    else:
        p = ROOT / f"interim/nfstream/cse-cic-ids2018/{a.day}.parquet"
        x = pq.read_table(p, columns=["bidirectional_first_seen_ms", "src_ip", "src_port", "dst_ip", "dst_port", "protocol",
                                      "src_file"]).to_pandas()
        x.columns = ["t", "a", "ap", "b", "bp", "proto", "src_file"]
        x["t"] = x["t"] / 1e3
        x["proto"] = x["proto"].astype(str)
    x["sid"] = np.arange(len(x), dtype="int64")
    ea = x["a"].astype(str) + "|" + x["ap"].astype(str)
    eb = x["b"].astype(str) + "|" + x["bp"].astype(str)
    lo, hi = np.where(ea < eb, ea, eb), np.where(ea < eb, eb, ea)
    x["k"] = pd.util.hash_pandas_object(pd.DataFrame({"p": x["proto"], "lo": lo, "hi": hi}), index=False).values
    owner = x["src_file"].map({f: (m.group(1) if (m := IP_RE.search(f)) else "") for f in x["src_file"].unique()})
    x["pref"] = np.where(owner == x["a"], 2, np.where(owner == x["b"], 1, 0))
    x = x.sort_values(["k", "t"], kind="mergesort")
    new = (x["k"] != x["k"].shift()) | (x["t"] - x["t"].shift() > a.tol)
    x["c"] = new.cumsum()
    nfile = x.groupby("c")["src_file"].transform("nunique")
    multi = x[nfile > 1]
    # kümede tercih edilen dosya: en yüksek pref, eşitlikte dosya adı
    best = (multi.sort_values(["c", "pref", "src_file"], ascending=[True, False, True])
                 .drop_duplicates("c")[["c", "src_file"]].rename(columns={"src_file": "best"}))
    x = x.merge(best, on="c", how="left")
    x["keep"] = x["best"].isna() | (x["src_file"] == x["best"])
    x["cluster_files"] = x.groupby("c")["src_file"].transform("nunique")
    out = x[["sid", "keep", "cluster_files"]].sort_values("sid")
    od = ROOT / "labels/final/cse-cic-ids2018" / a.sensor
    od.mkdir(parents=True, exist_ok=True)
    out.to_parquet(od / f"{a.day}.dedup.parquet", index=False)
    rep = dict(sensor=a.sensor, day=a.day, tol=a.tol, rows=int(len(out)), dropped=int((~out["keep"]).sum()),
               dropped_share=round(float((~out["keep"]).mean()), 4),
               clusters_multi_file=int(multi["c"].nunique()))
    fin = od / f"{a.day}.parquet"
    if fin.exists():
        f = pd.read_parquet(fin, columns=["sid", "cls", "inferred"]).sort_values("sid")
        f["keep"] = out["keep"].values
        lab = f["cls"] + np.where(f["inferred"], "*", "")
        rep["by_class"] = {k: dict(rows=int(v.size), dropped=int((~v).sum()))
                           for k, v in f.groupby(lab)["keep"]}
    (od / f"{a.day}.dedup.report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps(rep, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
