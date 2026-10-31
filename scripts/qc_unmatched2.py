#!/usr/bin/env python3
"""2018 eşleşmeyen Zeek akışlarının derin teşhisi (F3). Çıktı: /data/interim/qc/unmatched_2018_detail.txt
Genel: hedef adres türü (multicast/broadcast, link-local, AWS metadata, IPv6, diğer), en sık (resp_h, resp_p, proto).
Dosya bazında (en çok eşleşmeyen içeren dosyalar + aynı host'un diğer parçaları): zaman aralığı (UTC) ve CNS günü ile
örtüşmesi, eşleşmeyenlerin conn_state dağılımı, farklı hedef IP/port sayısı (tarama imzası), saldırı penceresi içinde
olma oranı.
"""
import datetime as dt
import ipaddress
import json
import pathlib
import sys

import pandas as pd
import pyarrow.parquet as pq

DAYS = ["Wednesday-28-02-2018", "Thursday-01-03-2018", "Friday-02-03-2018"]
OUT = pathlib.Path("/data/interim/qc/unmatched_2018_detail.txt")


def kind(ip):
    if ":" in ip:
        return "ipv6"
    try:
        a = ipaddress.ip_address(ip)
    except ValueError:
        return "geçersiz"
    if ip == "169.254.169.254":
        return "aws_metadata"
    if a.is_multicast or ip.endswith(".255") or ip == "255.255.255.255":
        return "multicast/broadcast"
    if a.is_link_local:
        return "link-local"
    return "iç" if a.is_private else "dış"


def utc(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%H:%M:%S")


def main():
    ref = json.load(open("/data/labels/source/cns2022/2018/_summary.json"))
    lines = []
    P = lines.append
    for day in DAYS:
        r = ref[f"{day}.csv"]
        lo = dt.datetime.fromisoformat(r["ts_min"]).timestamp(); hi = dt.datetime.fromisoformat(r["ts_max"]).timestamp()
        wins = [(dt.datetime.fromisoformat(w["first"]).timestamp(), dt.datetime.fromisoformat(w["last_end"]).timestamp())
                for w in r["attack_windows"].values()]
        tr = pd.read_parquet(f"/data/labels/transfer/cse-cic-ids2018/zeek/{day}.parquet", columns=["sid", "cls"]).sort_values("sid")
        x = pq.read_table(f"/data/interim/zeek/cse-cic-ids2018/{day}/parquet/conn.parquet",
                          columns=["ts", "id.orig_h", "id.resp_h", "id.resp_p", "proto", "conn_state", "service",
                                   "src_file"]).to_pandas()
        x["cls"] = tr["cls"].values
        u = x[x["cls"] == "unmatched"].copy()
        u["kind"] = u["id.resp_h"].map({ip: kind(ip) for ip in u["id.resp_h"].unique()})
        P(f"\n######## {day}  CNS aralığı {utc(lo)}–{utc(hi)} UTC; saldırı pencereleri: "
          + ", ".join(f"{utc(a)}–{utc(b)}" for a, b in wins))
        P(f"eşleşmeyen {len(u):,} / {len(x):,}")
        P("hedef türü: " + str(u["kind"].value_counts().to_dict()))
        P("conn_state: " + str(u["conn_state"].value_counts().head(8).to_dict()))
        P("service: " + str(u["service"].fillna("-").value_counts().head(8).to_dict()))
        top = u.groupby(["id.resp_h", "id.resp_p", "proto"]).size().sort_values(ascending=False).head(12)
        P("en sık hedefler:\n" + top.to_string())
        files = list(u["src_file"].value_counts().head(5).index)
        hosts = {f.split("-")[-1].split(" ")[0] for f in files}
        files += [f for f in x["src_file"].unique() if any(h and h in f for h in hosts) and f not in files]
        for f in files:
            xf, uf = x[x["src_file"] == f], u[u["src_file"] == f]
            inwin = sum(((uf["ts"] >= a) & (uf["ts"] <= b)).sum() for a, b in wins) if len(uf) else 0
            P(f"\n-- {f}: akış {len(xf):,}, eşleşmeyen {len(uf):,} ({len(uf)/max(1,len(xf)):.3f}); dosya zamanı "
              f"{utc(xf['ts'].min())}–{utc(xf['ts'].max())}; eşleşmeyen zamanı "
              + (f"{utc(uf['ts'].min())}–{utc(uf['ts'].max())}" if len(uf) else "-")
              + f"; CNS aralığı dışında {((uf['ts']<lo)|(uf['ts']>hi)).mean() if len(uf) else 0:.3f}; saldırı penceresinde {inwin/max(1,len(uf)):.3f}")
            if len(uf):
                P(f"   orig_h: {uf['id.orig_h'].value_counts().head(3).to_dict()}  farklı resp_h={uf['id.resp_h'].nunique():,} "
                  f"farklı resp_p={uf['id.resp_p'].nunique():,}")
                P(f"   conn_state: {uf['conn_state'].value_counts().head(6).to_dict()}  hedef türü: {uf['kind'].value_counts().to_dict()}")
                P(f"   en sık hedef: {uf.groupby(['id.resp_h','id.resp_p']).size().sort_values(ascending=False).head(5).to_dict()}")
    OUT.write_text("\n".join(lines) + "\n")
    print(f"yazıldı: {OUT} ({len(lines)} satır)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
