#!/usr/bin/env python3
"""Etiket aktarımı (K20r, K17r): CNS2022 akış etiketlerini Zeek / NFStream akışlarına aktarır.

Yöntem
  1. Anahtar: (protokol, kaynak IP, kaynak port, hedef IP, hedef port). Önce YÖNLÜ eşleşme
     (Zeek orig / NFStream src = CNS Src); bulunamazsa yön çevrilmiş eşleşme. ICMP'de portlar 0 kabul edilir.
  2. Zaman: sensör akışı [t0, t1] ile CNS akışı [t0, t1] çakışmalı (tolerans TOL sn).
  3. Sensör akışı başına: eşleşen CNS akışı sayısı (1:N), çakışma süreleri; saldırı çakışma oranı
        rho = saldırı çakışma süresi / toplam eşleşen çakışma süresi   (süreler 0 ise sayılarla)
     Attempted (attempted_cat != -1) saldırı sayılmaz.
  4. Sınıf:  unmatched | benign | attempted (eşleşmeler sadece benign+attempted) | attack (rho >= tau, tek aile)
             | uncertain (0 < rho < tau ya da birden fazla saldırı ailesi)
Çıktı
  /data/labels/transfer/<veri seti>/<sensör>/<gün>.parquet  (sid = sensör tablosundaki satır no)
  /data/labels/transfer/<veri seti>/<sensör>/<gün>.report.json

Kullanım: uv run python -I scripts/transfer_labels.py <cic2017|cic2018> <zeek|nfstream> <gün> [--tau 0.5] [--tol 1.0]
  gün: 2017 için Monday-WorkingHours ... ; 2018 için Wednesday-28-02-2018 ...
"""
import argparse
import os
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

KEY = ["proto", "a_ip", "a_p", "b_ip", "b_p"]
PROTO = {"tcp": 6, "udp": 17, "icmp": 1}


def paths(ds, sensor, day):
    if os.environ.get("YL_TEST_DIR"):  # test için
        d = pathlib.Path(os.environ["YL_TEST_DIR"])
        return d / "cns.parquet", d / f"{sensor}.parquet", d / "out"
    if ds == "cic2017":
        cns = pathlib.Path(f"/data/labels/source/cns2022/2017/{day.split('-')[0].lower()}.parquet")
        z = pathlib.Path(f"/data/interim/zeek/cic-ids2017/{day}/parquet/conn.parquet")
        n = pathlib.Path(f"/data/interim/nfstream/cic-ids2017/{day}.parquet")
        out = pathlib.Path(f"/data/labels/transfer/cic-ids2017/{sensor}")
    else:
        cns = pathlib.Path(f"/data/labels/source/cns2022/2018/{day}.parquet")
        z = pathlib.Path(f"/data/interim/zeek/cse-cic-ids2018/{day}/parquet/conn.parquet")
        n = pathlib.Path(f"/data/interim/nfstream/cse-cic-ids2018/{day}.parquet")
        out = pathlib.Path(f"/data/labels/transfer/cse-cic-ids2018/{sensor}")
    return cns, (z if sensor == "zeek" else n), out


def load_sensor(sensor, path):
    if sensor == "zeek":
        t = pq.read_table(path, columns=["ts", "duration", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p", "proto"]).to_pandas()
        df = pd.DataFrame({"proto": t["proto"].map(PROTO).fillna(0).astype("int16"),
                           "a_ip": t["id.orig_h"].astype(str), "a_p": t["id.orig_p"].astype("int64"),
                           "b_ip": t["id.resp_h"].astype(str), "b_p": t["id.resp_p"].astype("int64"),
                           "t0": t["ts"].astype("float64")})
        df["t1"] = df["t0"] + t["duration"].fillna(0.0).astype("float64")
    else:
        t = pq.read_table(path, columns=["src_ip", "src_port", "dst_ip", "dst_port", "protocol",
                                         "bidirectional_first_seen_ms", "bidirectional_last_seen_ms"]).to_pandas()
        df = pd.DataFrame({"proto": t["protocol"].astype("int16"),
                           "a_ip": t["src_ip"].astype(str), "a_p": t["src_port"].astype("int64"),
                           "b_ip": t["dst_ip"].astype(str), "b_p": t["dst_port"].astype("int64"),
                           "t0": t["bidirectional_first_seen_ms"] / 1e3, "t1": t["bidirectional_last_seen_ms"] / 1e3})
    df.loc[df["proto"] == 1, ["a_p", "b_p"]] = 0
    df["sid"] = np.arange(len(df), dtype="int64")
    return df


def load_cns(path):
    t = pq.read_table(path, columns=["src_ip", "src_port", "dst_ip", "dst_port", "proto", "ts_start_us", "ts_end_us",
                                     "label", "attempted_cat"]).to_pandas()
    df = pd.DataFrame({"proto": t["proto"].astype("int16"),
                       "a_ip": t["src_ip"].astype(str), "a_p": t["src_port"].astype("int64"),
                       "b_ip": t["dst_ip"].astype(str), "b_p": t["dst_port"].astype("int64"),
                       "c0": t["ts_start_us"] / 1e6, "c1": t["ts_end_us"] / 1e6, "label": t["label"].astype(str)})
    df.loc[df["proto"] == 1, ["a_p", "b_p"]] = 0
    att = t["attempted_cat"].fillna(-1).astype("int64") != -1
    df["kind"] = np.where(att, "attempted", np.where(df["label"] == "BENIGN", "benign", "attack"))
    df["family"] = df["label"].str.replace(r" - Attempted$", "", regex=True)
    df["cid"] = np.arange(len(df), dtype="int64")
    return df


def match(s, c, tol, parts=32):
    """Sensör ile CNS'yi anahtar + zaman çakışmasıyla eşleştirir; bellek için anahtar özetine göre parçalı."""
    hs = pd.util.hash_pandas_object(s[KEY], index=False).values % parts
    hc = pd.util.hash_pandas_object(c[KEY], index=False).values % parts
    out = []
    for p in range(parts):
        m = s.loc[hs == p, KEY + ["sid", "t0", "t1"]].merge(c.loc[hc == p, KEY + ["cid", "c0", "c1", "kind", "family"]], on=KEY)
        if m.empty:
            continue
        ov = np.minimum(m["t1"], m["c1"]) - np.maximum(m["t0"], m["c0"])
        m = m.loc[ov >= -tol, ["sid", "cid", "kind", "family"]].assign(w=np.maximum(ov[ov >= -tol], 0.0))
        out.append(m)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["sid", "cid", "kind", "family", "w"])


def classify(m, tau):
    m = m.assign(wa=np.where(m["kind"] == "attack", m["w"], 0.0), na=(m["kind"] == "attack").astype(int),
                 nt=(m["kind"] == "attempted").astype(int))
    g = m.groupby("sid").agg(n=("cid", "size"), w=("w", "sum"), wa=("wa", "sum"), na=("na", "sum"), nt=("nt", "sum"))
    fam = m[m["kind"] == "attack"].groupby("sid").agg(nfam=("family", "nunique"),
                                                      family=("family", lambda x: x.value_counts().index[0]))
    g = g.join(fam, how="left")
    g["nfam"] = g["nfam"].fillna(0).astype(int)
    g["rho"] = np.where(g["w"] > 0, g["wa"] / g["w"].where(g["w"] > 0, 1), g["na"] / g["n"])
    cls = np.select([(g["na"] == 0) & (g["nt"] == 0),
                     (g["na"] == 0) & (g["nt"] > 0),
                     (g["rho"] >= tau) & (g["nfam"] == 1)],
                    ["benign", "attempted", "attack"], default="uncertain")
    g["cls"] = cls
    g.loc[g["cls"] != "attack", "family"] = None
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds", choices=["cic2017", "cic2018"])
    ap.add_argument("sensor", choices=["zeek", "nfstream"])
    ap.add_argument("day")
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--tol", type=float, default=1.0)
    a = ap.parse_args()
    t_start = time.time()
    cns_p, sen_p, out_dir = paths(a.ds, a.sensor, a.day)
    s, c = load_sensor(a.sensor, sen_p), load_cns(cns_p)
    fwd = match(s, c, a.tol).assign(dir="fwd")
    rest = s[~s["sid"].isin(fwd["sid"])]
    c_rev = c.rename(columns={"a_ip": "b_ip", "a_p": "b_p", "b_ip": "a_ip", "b_p": "a_p"})
    rev = match(rest, c_rev, a.tol).assign(dir="rev")
    m = pd.concat([fwd, rev], ignore_index=True)
    g = classify(m, a.tau)
    g["dir"] = m.groupby("sid")["dir"].first()
    res = s[["sid", "proto"]].set_index("sid").join(g[["cls", "family", "rho", "n", "dir"]], how="left")
    res["cls"] = res["cls"].fillna("unmatched")
    res["n"] = res["n"].fillna(0).astype("int32")
    out_dir.mkdir(parents=True, exist_ok=True)
    res.reset_index().to_parquet(out_dir / f"{a.day}.parquet", index=False)
    # --- rapor
    atk = c[c["kind"] == "attack"]
    matched_c = set(m["cid"].unique())
    cov = (atk.assign(hit=atk["cid"].isin(matched_c)).groupby("family")["hit"].agg(["size", "mean"])
           .rename(columns={"size": "cns_flows", "mean": "coverage"}).round(4))
    rep = dict(dataset=a.ds, sensor=a.sensor, day=a.day, tau=a.tau, tol=a.tol,
               sensor_flows=int(len(s)), cns_flows=int(len(c)),
               classes={k: int(v) for k, v in res["cls"].value_counts().items()},
               class_share={k: round(float(v), 4) for k, v in res["cls"].value_counts(normalize=True).items()},
               reversed_share_of_matched=round(float((res["dir"] == "rev").sum() / max(1, res["dir"].notna().sum())), 4),
               one_to_n=dict(zip(["p50", "p90", "p99", "max"],
                                 [float(x) for x in np.percentile(res.loc[res["n"] > 0, "n"], [50, 90, 99, 100])])),
               unmatched_by_proto={str(k): int(v) for k, v in res.loc[res["cls"] == "unmatched", "proto"].value_counts().items()},
               attack_families_sensor={str(k): int(v) for k, v in res.loc[res["cls"] == "attack", "family"].value_counts().items()},
               cns_attack_coverage=cov.to_dict(orient="index"),
               seconds=round(time.time() - t_start, 1))
    (out_dir / f"{a.day}.report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
