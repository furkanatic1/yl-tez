#!/usr/bin/env python3
"""Aktarılmış etiketlere (transfer_labels.py) eşleşmeyen akışlar için kural tabanlı son sınıfları ekler (K33).

Sadece cls == "unmatched" akışlara uygulanır; CNS2022'den gelen sınıflar değişmez.
  R0 excluded_file : CNS2022 dışında kalan, güne ait olmayan kayıt dosyası (capWIN-J6GMIG1DQE5- ; IP'siz ad,
                     her üç günde aynı, 12:18-12:20 UTC)  -> değerlendirme ve eğitim dışı
  R1 attack (inferred): ele geçirilmiş host'tan (Infiltration öznesi, ele geçirme anından sonra) iç ağa giden
                     YANITSIZ akışlar = etiketsiz iç tarama  -> family "Infiltration - NMAP Portscan", inferred=True
                     (2018: CNS2022 NMAP etiketleri tarama sürerken kesiliyor; ör. Wed .24 tarama 21:42'ye kadar)
  R2 benign (inferred): altyapı/arka plan: IPv6, multicast/broadcast, link-local, AWS metadata 169.254.169.254,
                     AWS DNS (172.31.0.2:53)  -> benign, inferred=True (orijinal CICFlowMeter IPv6 işlemiyor)
  R3 background    : dış adresten iç host'a YANITSIZ akış (İnternet arka plan taraması; senaryonun parçası değil)
                     -> değerlendirmede ignore, eğitim dışı
  R4 unmatched     : geri kalan -> ignore, eğitim dışı (sayısı raporlanır)
Yanıtsız: Zeek conn_state ∈ {S0, REJ, RSTOS0, RSTR, SH, OTH}; NFStream dst2src_packets == 0.

Çıktı: /data/labels/final/<veri seti>/<sensör>/<gün>.parquet (sid, cls, family, inferred, rule) + .report.json
Kullanım: uv run python -I scripts/finalize_labels.py <cic2017|cic2018> <zeek|nfstream> <gün>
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

BAD_FILES = {"capWIN-J6GMIG1DQE5-"}
NO_REPLY = {"S0", "REJ", "RSTOS0", "RSTR", "SH", "OTH"}
INFRA_HOSTS = {"169.254.169.254", "172.31.0.2"}
ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))


def ipkind(ips):
    out = {}
    for ip in ips:
        if ":" in ip:
            out[ip] = "ipv6"
            continue
        try:
            a = ipaddress.ip_address(ip)
        except ValueError:
            out[ip] = "invalid"
            continue
        if ip in INFRA_HOSTS:
            out[ip] = "infra"
        elif a.is_multicast or ip.endswith(".255") or ip.endswith(".127") or ip == "255.255.255.255" or a.is_link_local:
            out[ip] = "mcast_bcast_ll"
        else:
            out[ip] = "private" if a.is_private else "public"
    return out


def compromised(ds, day):
    """Infiltration özneleri ve ele geçirme anı (epizodun ilk faz zamanı)."""
    p = ROOT / "labels/episodes" / f"episodes_{ds}_d900.parquet"
    if not p.exists():
        return {}
    e = pd.read_parquet(p)
    e = e[(e["day"] == day) & (e["group"] == "Infiltration")]
    return {s: float(g["start"].min()) for s, g in e.groupby("subject")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds", choices=["cic2017", "cic2018"])
    ap.add_argument("sensor", choices=["zeek", "nfstream"])
    ap.add_argument("day")
    a = ap.parse_args()
    dsdir = "cic-ids2017" if a.ds == "cic2017" else "cse-cic-ids2018"
    tr = pd.read_parquet(ROOT / f"labels/transfer/{dsdir}/{a.sensor}/{a.day}.parquet").sort_values("sid").reset_index(drop=True)
    if a.sensor == "zeek":
        p = ROOT / f"interim/zeek/{dsdir}/{a.day}/parquet/conn.parquet"
        cols = ["ts", "id.orig_h", "id.resp_h", "conn_state"] + (["src_file"] if a.ds == "cic2018" else [])
        x = pq.read_table(p, columns=cols).to_pandas().rename(columns={"ts": "t", "id.orig_h": "a", "id.resp_h": "b"})
        noreply = x["conn_state"].isin(NO_REPLY).values
    else:
        p = ROOT / f"interim/nfstream/{dsdir}/{a.day}.parquet"
        cols = ["bidirectional_first_seen_ms", "src_ip", "dst_ip", "dst2src_packets"] + (["src_file"] if a.ds == "cic2018" else [])
        x = pq.read_table(p, columns=cols).to_pandas().rename(columns={"src_ip": "a", "dst_ip": "b"})
        x["t"] = x.pop("bidirectional_first_seen_ms") / 1e3
        noreply = (x["dst2src_packets"] == 0).values
    assert len(x) == len(tr), "sensör tablosu ile aktarım satır sayısı farklı"
    kind = ipkind(pd.unique(pd.concat([x["a"], x["b"]])))
    ka, kb = x["a"].map(kind).values, x["b"].map(kind).values
    u = (tr["cls"] == "unmatched").values
    rule = np.full(len(tr), "", dtype=object)
    cls = tr["cls"].astype(object).values.copy()
    fam = tr["family"].astype(object).values.copy()
    inferred = np.zeros(len(tr), dtype=bool)

    def apply(mask, name, c, f=None, inf=False):
        m = u & mask & (rule == "")
        rule[m] = name
        cls[m] = c
        if f is not None:
            fam[m] = f
        inferred[m] = inf

    if "src_file" in x:
        apply(x["src_file"].isin(BAD_FILES).values, "R0", "excluded_file")
    comp = compromised(a.ds, a.day)
    for host, t0 in comp.items():
        apply((x["a"].values == host) & (kb == "private") & (x["t"].values >= t0) & noreply,
              "R1", "attack", "Infiltration - NMAP Portscan", True)
    infra = np.isin(ka, ["ipv6", "infra", "mcast_bcast_ll"]) | np.isin(kb, ["ipv6", "infra", "mcast_bcast_ll"])
    apply(infra, "R2", "benign", None, True)
    apply((ka == "public") & (kb == "private") & noreply, "R3", "background")
    apply(np.ones(len(tr), dtype=bool), "R4", "unmatched")
    out = tr[["sid"]].copy()
    out["cls"], out["family"], out["inferred"], out["rule"] = cls, fam, inferred, rule
    od = ROOT / f"labels/final/{dsdir}/{a.sensor}"
    od.mkdir(parents=True, exist_ok=True)
    out.to_parquet(od / f"{a.day}.parquet", index=False)
    rep = dict(dataset=a.ds, sensor=a.sensor, day=a.day, compromised={k: v for k, v in comp.items()},
               flows=int(len(out)), unmatched_before=int(u.sum()),
               rules={k: int(v) for k, v in pd.Series(rule[u]).value_counts().items()},
               final_classes={k: int(v) for k, v in out["cls"].value_counts().items()},
               inferred_attack=int(((out["cls"] == "attack") & out["inferred"]).sum()),
               transferred_attack=int(((out["cls"] == "attack") & ~out["inferred"]).sum()))
    (od / f"{a.day}.report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps(rep, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
