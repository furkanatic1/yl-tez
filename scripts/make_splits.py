#!/usr/bin/env python3
"""F5: eğitim / doğrulama / test bölmeleri (ANALYSIS_PLAN §4, K23r).

Her öznitelik dosyasının SATIR SIRASINA göre bir bölme etiketi üretir (train | val | test | excluded | purged):
  /data/splits/<veri seti>/<kat>/<sensör>/<gün>_flow.parquet       (row, split, reason)
  /data/splits/<veri seti>/<kat>/<sensör>/<gün>_W<W>.parquet       (row, split, reason)
Katlar:
  cic2017 / f17   : Monday -> train/val (aralıklı bloklar); Tue–Fri test
  cic2018 / fold1 : Wed -> train/val; Thu test
  cic2018 / fold2 : Wed + Thu -> train/val; Fri test
Train/val ayrımı (K40): gün, eğitime uygun satırların zaman aralığında 30 dk'lık bloklara bölünür; blok_no % 5 == 4
olan bloklar val, diğerleri train (doğrulama günün her saatini temsil eder). Pencereler için purge: val penceresinin
kapsadığı aralık (sonu - W, sonu] bir önceki train bloğuna taşıyorsa atılır. Akışlarda purge yok.
Train/val örneği olabilmek için: benign sınıf (akış) | m_attack_n == 0 ve m_warmup == False (pencere), ve 2018'de
  - ele geçirilmiş host'lar o gün bütünüyle dışarıda (Infiltration özneleri; Bot kurbanları Fri),
  - saldırgan/C2 IP'leri (K23r listesi) ile yapılan akışlar dışarıda,
  - o gün saldırı akışlarının iç uçları, epizod aralıkları ± GUARD sn boyunca dışarıda (varsayılan 3600).
Not: beacon geçmişi (3600 sn) bloklar arasında örtüşebilir (ham trafik geçmişi; etiket sızıntısı değil; K40 sınırlılığı).
K65 B7 (keşifsel): --no-exclusion -> etiket destekli hiçbir dışlama yapılmaz (saldırı/ignore sınıfları, ele geçirilmiş
host'lar, saldırgan IP'leri ve saldırı aralıkları eğitime girer); yalnız tekilleştirme (m_keep) ve pencerede ısınma
dakikaları (m_warmup; etiketle ilgisiz) dışarıda kalır. Etiketsiz bir üretim ortamındaki "kirli" eğitimin yaklaşığı.
Kullanım: uv run python -I scripts/make_splits.py <cic2017|cic2018> [--guard 3600] [--no-exclusion --suffix _nx]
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
BLOCK, VAL_EVERY = 1800.0, 5
ATTACKERS = {"cic2017": {"205.174.165.73", "172.16.0.1"}, "cic2018": {"18.219.211.138", "13.58.225.34"}}
NETS = {"cic2017": ipaddress.ip_network("192.168.10.0/24"), "cic2018": ipaddress.ip_network("172.31.64.0/18")}
DAYS = {"cic2017": ["Monday-WorkingHours", "Tuesday-WorkingHours", "Wednesday-workingHours", "Thursday-WorkingHours",
                    "Friday-WorkingHours"],
        "cic2018": ["Wednesday-28-02-2018", "Thursday-01-03-2018", "Friday-02-03-2018"]}
FOLDS = {"cic2017": {"f17": dict(trainval=["Monday-WorkingHours"], test=["Tuesday-WorkingHours", "Wednesday-workingHours",
                                                                         "Thursday-WorkingHours", "Friday-WorkingHours"])},
         "cic2018": {"fold1": dict(trainval=["Wednesday-28-02-2018"], test=["Thursday-01-03-2018"]),
                     "fold2": dict(trainval=["Wednesday-28-02-2018", "Thursday-01-03-2018"], test=["Friday-02-03-2018"]),
                     # plan §10.9 LODO; §11.7 A4 günler arası kalibrasyon (Thu = "cal": bütün uygun satırlar, blok yok)
                     "lodo": dict(trainval=["Thursday-01-03-2018", "Friday-02-03-2018"], test=["Wednesday-28-02-2018"]),
                     "xcal": dict(trainval=["Wednesday-28-02-2018"], cal=["Thursday-01-03-2018"], test=["Friday-02-03-2018"])}}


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


LEGACY_GRID = False  # --legacy-grid: mevcut deneylerin bölme kuralı (K84)


def assign(t, ok, role, lo_t, reason_bad, W=None):
    """role 'test' -> hepsi test. Değilse uygun satırlar aralıklı bloklarla train/val; W verilirse pencere purge'u."""
    n = len(t)
    if role == "test":
        return np.full(n, "test", dtype=object), np.full(n, "", dtype=object)
    if role == "cal":
        return np.where(ok, "cal", "excluded").astype(object), reason_bad.copy()
    split = np.full(n, "excluded", dtype=object)
    reason = reason_bad.copy()
    blk = np.floor((t - lo_t) / BLOCK)
    # K74/K84: ızgara başlangıcından önceki birkaç kayıt (blk = -1) eskiden -1 % 5 = 4 ile doğrulamaya düşüyordu. Yeni bölmelerde
    # bunlar "excluded" (neden pre_grid): eğitime de doğrulamaya da girmez. Mevcut deneylerin bölmeleri eski kuralla üretildi
    # (bu kayıtlar doğrulama kaybına girmiş olabilir; eşik kalibrasyonundan K73 ile çıkarıldı). Eski davranış: --legacy-grid.
    grid = (blk >= 0) | LEGACY_GRID
    is_val = grid & ((blk % VAL_EVERY) == (VAL_EVERY - 1))
    split[ok & grid & ~is_val] = "train"
    split[ok & is_val] = "val"
    reason[ok & ~grid] = "pre_grid"
    if W is not None:
        block_start = lo_t + blk * BLOCK
        pg = ok & is_val & ((t - W) < block_start)
        split[pg] = "purged"
    return split, reason


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds", choices=["cic2017", "cic2018"])
    ap.add_argument("--guard", type=float, default=3600.0)
    ap.add_argument("--folds", default=None, help="virgüllü kat listesi (varsayılan: hepsi)")
    ap.add_argument("--suffix", default="", help="kat dizini son eki (ör. _g30: güvenlik payı duyarlılığı)")
    ap.add_argument("--no-exclusion", action="store_true", help="K65 B7: etiket destekli dışlama yok (kirli eğitim)")
    ap.add_argument("--legacy-grid", action="store_true", help="K84: mevcut deneylerin bölmeleri (ızgara öncesi kayıtlar doğrulamada)")
    a = ap.parse_args()
    global LEGACY_GRID
    LEGACY_GRID = a.legacy_grid
    d = dsdir(a.ds)
    rep = {}
    rep["legacy_grid"] = bool(a.legacy_grid)  # K90: bölme protokolü kayda geçer
    ctx = {day: day_context(a.ds, day, a.guard) for day in DAYS[a.ds]} if a.ds == "cic2018" else \
          {day: (set(), set(), []) for day in DAYS[a.ds]}
    for fold, spec in FOLDS[a.ds].items():
        if a.folds and fold not in a.folds.split(","):
            continue
        fold_dir = fold + a.suffix
        for sensor in ("zeek", "nfstream"):
            od = ROOT / f"splits/{a.ds}/{fold_dir}/{sensor}"
            od.mkdir(parents=True, exist_ok=True)
            for day in spec["trainval"] + spec.get("cal", []) + spec["test"]:
                role = "trainval" if day in spec["trainval"] else ("cal" if day in spec.get("cal", []) else "test")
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
                if a.no_exclusion:  # K65 B7: yalnız tekilleştirme
                    checks = [("dedup_drop", ~fl["m_keep"].to_numpy())]
                for name, m in checks:
                    bad[(bad == "") & m] = name
                ok = bad == ""
                # blok başlangıcı: sadece eğitime uygun satırların zamanlarından, uç değerlere dayanıklı (%0,1)
                lo_t = float(np.nanquantile(t[ok] if ok.any() else t, 0.001))
                if role == "trainval":
                    rep[f"{fold_dir}/{sensor}/{day}/blocks_from_utc"] = pd.Timestamp(lo_t, unit="s").strftime("%H:%M:%S") + \
                        f" (ham min {pd.Timestamp(np.nanmin(t), unit='s'):%Y-%m-%d %H:%M})"
                sp, rs = assign(t, ok, role, lo_t, bad)
                pd.DataFrame({"row": np.arange(len(fl)), "split": sp, "reason": rs}).to_parquet(od / f"{day}_flow.parquet", index=False)
                rep[f"{fold_dir}/{sensor}/{day}/flow"] = pd.Series(sp).value_counts().to_dict()
                for wp in sorted(glob.glob(str(ROOT / f"features/window/{d}/{sensor}/{day}_W*.parquet"))):
                    W = pathlib.Path(wp).stem.split("_W")[-1]
                    w = pq.read_table(wp, columns=["m_host", "m_end", "m_attack_n", "m_warmup"]).to_pandas()
                    tw = w["m_end"].to_numpy().astype(float)
                    badw = np.full(len(w), "", dtype=object)
                    wchecks = [("attack_window", (w["m_attack_n"] > 0).to_numpy()), ("warmup", w["m_warmup"].to_numpy()),
                               ("compromised_host", w["m_host"].isin(comp).to_numpy()),
                               ("attack_guard", w["m_host"].isin(involved).to_numpy() & in_intervals(tw, intervals))]
                    if a.no_exclusion:  # K65 B7: yalnız ısınma dakikaları (etiketle ilgisiz)
                        wchecks = [("warmup", w["m_warmup"].to_numpy())]
                    for name, m in wchecks:
                        badw[(badw == "") & m] = name
                    spw, rsw = assign(tw, badw == "", role, lo_t, badw, W=float(W))
                    pd.DataFrame({"row": np.arange(len(w)), "split": spw, "reason": rsw}).to_parquet(od / f"{day}_W{W}.parquet", index=False)
                    rep[f"{fold_dir}/{sensor}/{day}/W{W}"] = pd.Series(spw).value_counts().to_dict()
    sd = ROOT / f"splits/{a.ds}"
    meta = dict(ds=a.ds, guard=a.guard, no_exclusion=bool(a.no_exclusion), block_s=BLOCK, val_every=VAL_EVERY, attackers=sorted(ATTACKERS[a.ds]),
                context={day: dict(compromised=sorted(c), involved=len(i), intervals=len(iv)) for day, (c, i, iv) in ctx.items()},
                counts=rep)
    tag = (a.folds or "all").replace(",", "+") + a.suffix
    (sd / ("splits_report.json" if not a.folds and not a.suffix else f"splits_report_{tag}.json")).write_text(
        json.dumps(meta, indent=1, ensure_ascii=False))
    for k, v in rep.items():
        if k.endswith("/flow") or k.endswith("/W300") or k.endswith("blocks_from_utc"):
            print(f"{k:<70} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
