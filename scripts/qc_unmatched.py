#!/usr/bin/env python3
"""2018 etiket aktarımında eşleşmeyen (unmatched) akışların nedenlerini ayrıştırır (F3 kalite kontrolü).

Sorular: Eşleşmeyenler (a) onarılmış/kırpılmış dosyalarda mı yoğun (CNS2022 bozuk dosyaları yarıda
bırakmış olabilir), (b) CNS2022'nin zaman aralığı dışında mı, (c) hangi protokolde, (d) saldırıyla ilgili
host'lara (epizod özneleri + saldırgan/C2) dokunuyor mu, (e) hangi makine dosyalarında toplanıyor?
Kullanım: uv run python -I scripts/qc_unmatched.py [zeek|nfstream ...]
"""
import datetime as dt
import json
import pathlib
import sys

import pandas as pd
import pyarrow.parquet as pq

DAYS = ["Wednesday-28-02-2018", "Thursday-01-03-2018", "Friday-02-03-2018"]
ATTACKERS = {"18.219.211.138", "13.58.225.34"}  # K23r: elle belirlenmiş 2018 saldırgan/C2 adresleri


def subjects():
    r = json.load(open("/data/labels/episodes/report_cic2018.json"))
    return {ip for g in r["subjects"].values() for v in g.values() for ip in v["subjects"]}


def main(sensors):
    subj = subjects()
    rel = subj | ATTACKERS
    ref = json.load(open("/data/labels/source/cns2022/2018/_summary.json"))
    for s in sensors:
        for day in DAYS:
            tr = pd.read_parquet(f"/data/labels/transfer/cse-cic-ids2018/{s}/{day}.parquet", columns=["sid", "cls"])
            if s == "zeek":
                p = f"/data/interim/zeek/cse-cic-ids2018/{day}/parquet/conn.parquet"
                x = pq.read_table(p, columns=["ts", "id.orig_h", "id.resp_h", "proto", "src_file", "fix_status"]).to_pandas()
                x = x.rename(columns={"ts": "t", "id.orig_h": "a", "id.resp_h": "b"})
            else:
                p = f"/data/interim/nfstream/cse-cic-ids2018/{day}.parquet"
                x = pq.read_table(p, columns=["bidirectional_first_seen_ms", "src_ip", "dst_ip", "protocol", "src_file",
                                              "fix_status"]).to_pandas()
                x = x.rename(columns={"src_ip": "a", "dst_ip": "b", "protocol": "proto"})
                x["t"] = x.pop("bidirectional_first_seen_ms") / 1e3
            x["cls"] = tr.sort_values("sid")["cls"].values
            u = x["cls"] == "unmatched"
            r = ref[f"{day}.csv"]
            lo = dt.datetime.fromisoformat(r["ts_min"]).timestamp()
            hi = dt.datetime.fromisoformat(r["ts_max"]).timestamp()
            fixed = x["fix_status"] != ""
            out_rng = (x["t"] < lo) | (x["t"] > hi)
            touches = x["a"].isin(rel) | x["b"].isin(rel)
            print(f"== {s} {day}: akış={len(x):,} eşleşmeyen={u.sum():,} ({u.mean():.4f})")
            print(f"   onarılmış dosyalar: akışların %{100*fixed.mean():.1f}'i; eşleşmeyenlerin %{100*fixed[u].mean():.1f}'i; "
                  f"eşleşmeyen oranı onarılmış={u[fixed].mean():.4f} / diğer={u[~fixed].mean():.4f}")
            print(f"   CNS zaman aralığı dışında: eşleşmeyenlerin %{100*out_rng[u].mean():.1f}'i")
            print(f"   protokol (eşleşmeyen): {x.loc[u, 'proto'].value_counts().head(4).to_dict()}")
            print(f"   saldırıyla ilgili host'a dokunan eşleşmeyen: {int((u & touches).sum()):,}  "
                  f"(bu host'ların akışlarında eşleşmeyen oranı {u[touches].mean():.4f})")
            top = (x.assign(u=u).groupby("src_file")["u"].agg(["sum", "mean", "size"]).sort_values("sum", ascending=False).head(5))
            top.index = [i[:40] for i in top.index]
            print("   en çok eşleşmeyen içeren dosyalar (sayı, oran, akış):")
            print("   " + top.round(3).to_string().replace("\n", "\n   "))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["zeek", "nfstream"]))
