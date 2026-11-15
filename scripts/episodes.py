#!/usr/bin/env python3
"""Saldırı epizodlarını CNS2022 etiketlerinden türetir (K25, §12 madde 5; F3).

Tanım
  grup   : etiket ailesi; "Infiltration*" -> Infiltration, "Botnet*" -> Botnet, diğerleri etiketin kendisi
  özne   : epizodun ait olduğu iç host. Ele geçirilen host'un saldırılarında (Botnet, Infiltration) saldırgan
           OLMAYAN uç (kaynak saldırgansa hedef); dışarıdan bir hedefe yapılan saldırılarda (DoS, DDoS, Web,
           Patator, PortScan, Heartbleed) akışın HEDEFİ.
           Saldırgan = RFC1918 dışı IP'ler (dış saldırgan, C2, Dropbox vb.) + bilinen saldırgan NAT adresi
           (CIC-IDS-2017 güvenlik duvarı 172.16.0.1).
  epizod : aynı (gün, grup, özne) için başlangıç zamanına göre sıralı saldırı akışları; ardışık iki akış
           arasındaki boşluk > Δ ise yeni epizod. Δ dedektör çıktısına bakılmadan, buradaki boşluk dağılımından
           seçilir ve dondurulur. Attempted akışlar epizoda dahil edilmez (K17r) ama sayıları raporlanır.
  faz    : grup içindeki alt etiket (ör. Infiltration - Dropbox Download / Communication / NMAP Portscan);
           epizod satırında her fazın ilk görüldüğü an tutulur.
Çıktı
  /data/labels/episodes/episodes_<veri seti>_d<Δ>.parquet   (Δ başına)
  /data/labels/episodes/report_<veri seti>.json              (Δ adaylarına göre epizod sayıları, boşluk yüzdelikleri,
                                                                özne ve karşı taraf IP'leri -> K23r)
K17r duyarlılığı ("attempted = saldırı; epizod ilk denemede başlar"): --with-attempted ile attempted akışlar da epizoda
katılır ve episodes_<veri seti>_d<Δ>_att.parquet yazılır (ana dosyalara dokunulmaz).
Kullanım: uv run python -I scripts/episodes.py [--deltas 60,300,900,1800,3600] [--with-attempted]
"""
import argparse
import ipaddress
import glob
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SRC = pathlib.Path(os.environ.get("YL_LABELS_SRC", "/data/labels/source/cns2022"))
OUT = pathlib.Path(os.environ.get("YL_EPISODES_OUT", "/data/labels/episodes"))
SUBJECT_IS_SRC = ("Infiltration", "Botnet")
ATTACKER_NAT = {"172.16.0.1"}  # CIC-IDS-2017: saldırgan trafiği güvenlik duvarında bu adrese NAT'lanıyor


def is_attacker(ip):
    try:
        return ip in ATTACKER_NAT or not ipaddress.ip_address(ip).is_private
    except ValueError:
        return False


def group_of(label):
    for g in SUBJECT_IS_SRC:
        if label.startswith(g):
            return g
    return label


def load(ds):
    files = sorted(glob.glob(str(SRC / ("2017" if ds == "cic2017" else "2018") / "*.parquet")))
    out = []
    for f in files:
        t = pq.read_table(f, columns=["src_ip", "dst_ip", "dst_port", "proto", "ts_start_us", "ts_end_us", "label",
                                      "attempted_cat"]).to_pandas()
        t = t[t["label"] != "BENIGN"].copy()
        t["day"] = pathlib.Path(f).stem
        out.append(t)
    d = pd.concat(out, ignore_index=True)
    d["attempted"] = d["attempted_cat"].fillna(-1).astype(int) != -1
    d["phase"] = d["label"].str.replace(r" - Attempted$", "", regex=True)
    d["group"] = d["phase"].map(group_of)
    ips = pd.unique(pd.concat([d["src_ip"], d["dst_ip"]]))
    att = {ip: is_attacker(ip) for ip in ips}
    src_att, dst_att = d["src_ip"].map(att), d["dst_ip"].map(att)
    grp_src = d["group"].isin(SUBJECT_IS_SRC)
    # Kurban kümesi (Bot/Infiltration): saldırganla (dış IP / NAT) konuşan saldırgan-olmayan uçlar, gün+grup bazında.
    # İç taramada yönü ters kaydedilmiş akışlar (hedef -> ele geçirilmiş host) taranan hedefi özne yapmasın diye.
    one = grp_src & (src_att != dst_att)
    vic = set((d["day"] + "|" + d["group"] + "|" + np.where(src_att, d["dst_ip"], d["src_ip"]))[one])
    k_src = d["day"] + "|" + d["group"] + "|" + d["src_ip"]
    k_dst = d["day"] + "|" + d["group"] + "|" + d["dst_ip"]
    src_is_subj = np.where(grp_src,
                           k_src.isin(vic) | (~k_dst.isin(vic) & ~src_att),
                           False)
    d["subject"] = np.where(src_is_subj, d["src_ip"], d["dst_ip"])
    d["counterpart"] = np.where(src_is_subj, d["dst_ip"], d["src_ip"])
    d["t0"] = d["ts_start_us"] / 1e6
    d["t1"] = d["ts_end_us"] / 1e6
    return d


def build(a, delta):
    a = a.sort_values(["day", "group", "subject", "t0"]).copy()
    key = ["day", "group", "subject"]
    prev_end = a.groupby(key)["t1"].transform(lambda s: s.cummax().shift())
    new = prev_end.isna() | (a["t0"] - prev_end > delta)
    a["ep"] = new.astype(int).groupby([a[k] for k in key]).cumsum()
    rows = []
    for (day, grp, subj, ep), e in a.groupby(key + ["ep"], sort=True):
        phases = e.groupby("phase")["t0"].min().sort_values()
        rows.append(dict(day=day, group=grp, subject=subj, episode=int(ep), start=float(e["t0"].min()),
                         end=float(e["t1"].max()), n_flows=int(len(e)),
                         counterparts=int(e["counterpart"].nunique()),
                         phases=json.dumps({k: round(float(v), 6) for k, v in phases.items()}, ensure_ascii=False)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deltas", default="60,300,900,1800,3600")
    ap.add_argument("--with-attempted", action="store_true")
    a = ap.parse_args()
    deltas = [int(x) for x in a.deltas.split(",")]
    OUT.mkdir(parents=True, exist_ok=True)
    for ds in ("cic2017", "cic2018"):
        d = load(ds)
        att, real = d[d["attempted"]], d[~d["attempted"]]
        # boşluk dağılımı: aynı (gün, grup, özne) içinde ardışık akışların başlangıçları arası
        s = real.sort_values(["day", "group", "subject", "t0"])
        gaps = s.groupby(["day", "group", "subject"])["t0"].diff().dropna()
        rep = dict(dataset=ds, attack_flows=int(len(real)), attempted_flows=int(len(att)),
                   gap_s_percentiles={f"p{q}": round(float(np.percentile(gaps, q)), 2) for q in (50, 90, 99, 99.9)}
                   if len(gaps) else {},
                   gaps_over_s={str(t): int((gaps > t).sum()) for t in deltas},
                   subjects={}, episodes_by_delta={})
        for (day, grp), e in real.groupby(["day", "group"]):
            rep["subjects"].setdefault(day, {})[grp] = dict(
                subjects=sorted(e["subject"].unique().tolist()),
                top_counterparts=e["counterpart"].value_counts().head(5).to_dict(),
                attackers=sorted({ip for ip in pd.concat([e["src_ip"], e["dst_ip"]]).unique() if is_attacker(ip)}))
        if a.with_attempted:
            for dl in deltas:
                ep = build(d, dl)
                ep.insert(0, "dataset", ds)
                ep.insert(1, "delta_s", dl)
                ep.to_parquet(OUT / f"episodes_{ds}_d{dl}_att.parquet", index=False)
                print(f"== {ds} (attempted dahil) Δ={dl}s epizod={len(ep)} {ep.groupby('group').size().to_dict()}")
            continue
        for dl in deltas:
            ep = build(real, dl)
            ep.insert(0, "dataset", ds)
            ep.insert(1, "delta_s", dl)
            ep.to_parquet(OUT / f"episodes_{ds}_d{dl}.parquet", index=False)
            rep["episodes_by_delta"][str(dl)] = dict(
                total=int(len(ep)),
                by_group={g: int(n) for g, n in ep.groupby("group").size().items()})
        (OUT / f"report_{ds}.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
        print(f"== {ds}: saldırı akışı={rep['attack_flows']:,} attempted={rep['attempted_flows']:,} boşluk={rep['gap_s_percentiles']}")
        for dl in deltas:
            e = rep["episodes_by_delta"][str(dl)]
            print(f"   Δ={dl:>5}s  epizod={e['total']:>5}  {e['by_group']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
