#!/usr/bin/env python3
"""F5: eğitim / doğrulama / test bölmeleri (ANALYSIS_PLAN §4, K23r).

Her öznitelik dosyasının SATIR SIRASINA göre bir bölme etiketi üretir (train | val | test | excluded | purged):
  /data/splits/<veri seti>/<kat>/<sensör>/<gün>_flow.parquet       (row, split, reason)
  /data/splits/<veri seti>/<kat>/<sensör>/<gün>_W<W>.parquet       (row, split, reason)
Katlar:
  cic2017 / f17   : Monday ilk %80 train, son %20 val; Tue–Fri test
  cic2018 / fold1 : Wed ilk %80 train, son %20 val; Thu test
  cic2018 / fold2 : Wed ve Thu her biri gün içinde ilk %80 train, son %20 val; Fri test
Train/val örneği olabilmek için: benign sınıf (akış) | m_attack_n == 0 ve m_warmup == False (pencere), ve 2018'de
  - ele geçirilmiş host'lar o gün bütünüyle dışarıda (Infiltration özneleri; Bot kurbanları Fri),
  - saldırgan/C2 IP'leri (K23r listesi) ile yapılan akışlar dışarıda,
  - o gün saldırı akışlarının iç uçları, epizod aralıkları ± GUARD sn boyunca dışarıda (varsayılan 3600).
Purge: val pencerelerinden sınırdan sonraki ilk 900 + 3600 sn atılır (pencere + beacon geçmişi).
Kullanım: uv run python -I scripts/make_splits.py <cic2017|cic2018> [--guard 3600]
"""
import argparse
import glob
import ipaddress
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
TRAIN_FRAC, PURGE = 0.8, 900 + 3600
ATTACKERS = {"cic2017": {"205.174.165.73", "172.16.0.1"}, "cic2018": {"18.219.211.138", "13.58.225.34"}}
NETS = {"cic2017": ipaddress.ip_network("192.168.10.0/24"), "cic2018": ipaddress.ip_network("172.31.64.0/18")}
DAYS = {"cic2017": ["Monday-WorkingHours", "Tuesday-WorkingHours", "Wednesday-workingHours", "Thursday-WorkingHours",
                    "Friday-WorkingHours"],
        "cic2018": ["Wednesday-28-02-2018", "Thursday-01-03-2018", "Friday-02-03-2018"]}
FOLDS = {"cic2017": {"f17": dict(trainval=["Monday-WorkingHours"], test=["Tuesday-WorkingHours", "Wednesday-workingHours",
                                                                         "Thursday-WorkingHours", "Friday-WorkingHours"])},
         "cic2018": {"fold1": dict(trainval=["Wednesday-28-02-2018"], test=["Thursday-01-03-2018"]),
                     "fold2": dict(trainval=["Wednesday-28-02-2018", "Thursday-01-03-2018"], test=["Friday-02-03-2018"])}}


def dsdir(ds):
    return "cic-ids2017" if ds == "cic2017" else "cse-cic-ids2018"


def internal(ips, net):
    out = {}
    for ip in ips:
        try:
            a = ipaddress.ip_address(ip)
            out[ip] = a.version == 4 and a in net
        except ValueError:
            out[ip] = False
    return out


def day_context(ds, day, guard):
    """O günün dışlama bağlamı: ele geçirilmiş host'lar, saldırıya karışan iç uçlar ve dışlama aralıkları."""
    epi = ROOT / "labels/episodes" / f"episodes_{ds}_d900.parquet"
    comp, intervals = set(), []
    if epi.exists():
        e = pd.read_parquet(epi)
        key = day if ds == "cic2018" else day.split("-")[0].lower()
        e = e[e["day"] == key]
        comp = set(e.loc[e["group"].isin(["Infiltration", "Botnet"]), "subject"])
        intervals = list(zip(e["start"] - guard, e["end"] + guard))
    # saldırı akışlarının iç uçları (bütün sensörler aynı etiketleri paylaşır; Zeek dosyasından okunur)
    f = pq.read_table(ROOT / f"features/flow/{dsdir(ds)}/zeek/{day}.parquet", columns=["m_a", "m_b", "m_cls"]).to_pandas()
    att = f[f["m_cls"] == "attack"]
    ends = pd.unique(pd.concat([att["m_a"], att["m_b"]]))
    imap = internal(ends, NETS[ds])
    involved = {ip for ip in ends if imap[ip]}
    return comp, involved, intervals


def in_intervals(t, intervals):
    m = np.zeros(len(t), dtype=bool)
    for lo, hi in intervals:
        m |= (t >= lo) & (t <= hi)
    return m


def assign(t, ok, role, boundary, reason_bad, is_window):
    """role: 'trainval' ya da 'test'. boundary: train/val zaman sınırı."""
    n = len(t)
    split = np.full(n, "test" if role == "test" else "excluded", dtype=object)
    reason = np.full(n, "" if role == "test" else "", dtype=object)
    if role == "test":
        return split, reason
    tr = ok & (t <= boundary)
    va = ok & (t > boundary)
    split[tr], split[va] = "train", "val"
    if is_window:
        pg = va & (t <= boundary + PURGE)
        split[pg] = "purged"
    reason[~ok] = reason_bad[~ok]
    return split, reason


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds", choices=["cic2017", "cic2018"])
    ap.add_argument("--guard", type=float, default=3600.0)
    a = ap.parse_args()
    d = dsdir(a.ds)
    rep = {}
    ctx = {day: day_context(a.ds, day, a.guard) for day in DAYS[a.ds]} if a.ds == "cic2018" else \
          {day: (set(), set(), []) for day in DAYS[a.ds]}
    for fold, spec in FOLDS[a.ds].items():
        for sensor in ("zeek", "nfstream"):
            od = ROOT / f"splits/{a.ds}/{fold}/{sensor}"
            od.mkdir(parents=True, exist_ok=True)
            for day in spec["trainval"] + spec["test"]:
                role = "trainval" if day in spec["trainval"] else "test"
                comp, involved, intervals = ctx[day]
                fl = pq.read_table(ROOT / f"features/flow/{d}/{sensor}/{day}.parquet",
                                   columns=["m_kind", "m_keep", "m_cls", "m_a", "m_b", "m_t_export"]).to_pandas()
                t = fl["m_t_export"].to_numpy()
                bad = np.full(len(fl), "", dtype=object)
                ends_bad_att = fl["m_a"].isin(ATTACKERS[a.ds]) | fl["m_b"].isin(ATTACKERS[a.ds])
                ends_comp = fl["m_a"].isin(comp) | fl["m_b"].isin(comp)
                ends_inv = (fl["m_a"].isin(involved) | fl["m_b"].isin(involved)).to_numpy() & in_intervals(t, intervals)
                checks = [("not_benign", ~fl["m_cls"].eq("benign").to_numpy()), ("dedup_drop", ~fl["m_keep"].to_numpy()),
                          ("attacker_ip", ends_bad_att.to_numpy()), ("compromised_host", ends_comp.to_numpy()),
                          ("attack_guard", ends_inv)]
                for name, m in checks:
                    bad[(bad == "") & m] = name
                ok = bad == ""
                # sınır: sadece eğitime girebilecek satırların zaman aralığından, uç değerlere dayanıklı (%0,1–%99,9)
                if ok.any():
                    lo_t, hi_t = np.nanquantile(t[ok], [0.001, 0.999])
                else:
                    lo_t, hi_t = np.nanquantile(t, [0.001, 0.999])
                boundary = lo_t + TRAIN_FRAC * (hi_t - lo_t)
                if role == "trainval":
                    rep[f"{fold}/{sensor}/{day}/boundary_utc"] = pd.Timestamp(boundary, unit="s").strftime("%H:%M:%S") + \
                        f" (aralık {pd.Timestamp(lo_t, unit='s'):%H:%M}–{pd.Timestamp(hi_t, unit='s'):%H:%M}; ham min {pd.Timestamp(np.nanmin(t), unit='s'):%Y-%m-%d %H:%M})"
                sp, rs = assign(t, ok, role, boundary, bad, False)
                pd.DataFrame({"row": np.arange(len(fl)), "split": sp, "reason": rs}).to_parquet(od / f"{day}_flow.parquet", index=False)
                rep[f"{fold}/{sensor}/{day}/flow"] = pd.Series(sp).value_counts().to_dict()
                for wp in sorted(glob.glob(str(ROOT / f"features/window/{d}/{sensor}/{day}_W*.parquet"))):
                    W = pathlib.Path(wp).stem.split("_W")[-1]
                    w = pq.read_table(wp, columns=["m_host", "m_end", "m_attack_n", "m_warmup"]).to_pandas()
                    tw = w["m_end"].to_numpy().astype(float)
                    badw = np.full(len(w), "", dtype=object)
                    wchecks = [("attack_window", (w["m_attack_n"] > 0).to_numpy()), ("warmup", w["m_warmup"].to_numpy()),
                               ("compromised_host", w["m_host"].isin(comp).to_numpy()),
                               ("attack_guard", w["m_host"].isin(involved).to_numpy() & in_intervals(tw, intervals))]
                    for name, m in wchecks:
                        badw[(badw == "") & m] = name
                    spw, rsw = assign(tw, badw == "", role, boundary, badw, True)
                    pd.DataFrame({"row": np.arange(len(w)), "split": spw, "reason": rsw}).to_parquet(od / f"{day}_W{W}.parquet", index=False)
                    rep[f"{fold}/{sensor}/{day}/W{W}"] = pd.Series(spw).value_counts().to_dict()
    sd = ROOT / f"splits/{a.ds}"
    meta = dict(ds=a.ds, guard=a.guard, train_frac=TRAIN_FRAC, purge=PURGE, attackers=sorted(ATTACKERS[a.ds]),
                context={day: dict(compromised=sorted(c), involved=len(i), intervals=len(iv)) for day, (c, i, iv) in ctx.items()},
                counts=rep)
    (sd / "splits_report.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    for k, v in rep.items():
        if k.endswith("/flow") or k.endswith("/W300") or k.endswith("boundary_utc"):
            print(f"{k:<70} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
