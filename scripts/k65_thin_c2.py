#!/usr/bin/env python3
"""K65 B6 (KEŞİFSEL; sonuçlar görüldükten sonra, sapma kaydı 2026-12-12): C2 iletişiminin inceltilmesi (düşük hızlı beacon).

Soru: 2018 Cuma'daki Ares botları C2 sunucusunu 0,5–2 sn aralıkla yokluyor (dakikada ~34 bağlantı). Host bağlamı daha
yavaş bir beacon'ı da yakalar mı? Bot ↔ C2 akış kayıtlarından her bot için en fazla k saniyede bir başlangıç tutulur;
diğer bütün trafik aynen kalır. Model ve eşik değişmez (aynı eğitim günleri); yalnız test günü öznitelikleri inceltilmiş
akışlardan yeniden üretilir (window_features.py, beacon_features.py; YL_DATA=<varyant kökü>).
Varyantlar (ad=k[:jitter]):
  k0   : inceltme yok (kontrol: yeniden üretim hattının ana sonuçları tekrarladığını gösterir)
  k60  : bot başına dakikada en fazla bir C2 akışı (Cobalt Strike varsayılan uyku süresi ölçeği)
  k300 : 5 dakikada bir;  k900 : 15 dakikada bir
  j300 : ardışık tutulan başlangıçlar arası k·U(0,5; 1,5) (k = 300; sabit tohumlu jitter)
Seçim: bot başına C2 akış başlangıçları zaman sırasıyla dolaşılır; bir başlangıç, son tutulan başlangıçtan en az aralık
kadar sonraysa tutulur (aynı başlangıç anına sahip kayıtlar birlikte tutulur ya da atılır). C2 akışı = bir ucu Cuma botnet
epizodlarının öznesi (10 kurban), diğer ucu C2 adresi olan kayıt (yön fark etmez; final ve ara kayıtlar).
Yalnız pencere/beacon öznitelik üretiminin okuduğu sütunlar yazılır (disk).
Kullanım: .venv/bin/python -u -I scripts/k65_thin_c2.py [--out /data/k65/thin] [--variants k0=0,k60=60,k300=300,k900=900,j300=300:j]
Çıktı: <out>/<ad>/features/flow/cse-cic-ids2018/<sensör>/Friday-02-03-2018.parquet + <out>/thin_report.json
"""
import argparse
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
DAY = "Friday-02-03-2018"
C2 = "18.219.211.138"
COLS = ["m_kind", "m_t_export", "m_t_start", "m_a", "m_b", "m_dport", "m_cls", "m_inferred", "m_keep", "f_noreply", "c_proto",
        # Zeek
        "f_orig_bytes", "f_resp_bytes", "f_duration", "c_service", "f_dns_n", "f_dns_nx", "f_dns_qent", "f_ssl_n", "f_ssl_nosni",
        # NFStream
        "f_src2dst_bytes", "f_dst2src_bytes", "f_bidirectional_duration_ms", "c_app_cat", "c_app", "f_sni_missing"]


def bots():
    e = pd.read_parquet(ROOT / "labels/episodes/episodes_cic2018_d900.parquet")
    b = sorted(set(e.loc[(e["day"] == DAY) & (e["group"] == "Botnet"), "subject"]))
    if len(b) != 10:
        raise SystemExit(f"HATA: Cuma botnet öznesi sayısı 10 değil: {b}")
    return b


def select_starts(starts, k, jitter, rng):
    """Sıralı benzersiz başlangıçlardan açgözlü seçim; k = 0 -> hepsi."""
    if k <= 0 or not len(starts):
        return starts
    keep = [starts[0]]
    gap = k * (rng.uniform(0.5, 1.5) if jitter else 1.0)
    for t in starts[1:]:
        if t - keep[-1] >= gap:
            keep.append(t)
            gap = k * (rng.uniform(0.5, 1.5) if jitter else 1.0)
    return np.asarray(keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/k65/thin")
    ap.add_argument("--variants", default="k0=0,k60=60,k300=300,k900=900,j300=300:j")
    ap.add_argument("--sensors", default="zeek,nfstream")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    B = bots()
    variants = []
    for spec in a.variants.split(","):
        name, v = spec.split("=")
        k, _, j = v.partition(":")
        variants.append((name, float(k), j == "j"))
    rep = dict(day=DAY, c2=C2, bots=B, variants={n: dict(k=k, jitter=j) for n, k, j in variants}, counts={})
    for sensor in a.sensors.split(","):
        src = ROOT / f"features/flow/cse-cic-ids2018/{sensor}/{DAY}.parquet"
        names = pq.read_schema(src).names
        x = pq.read_table(src, columns=[c for c in COLS if c in names]).to_pandas()
        bot_side = np.where(x["m_b"].eq(C2) & x["m_a"].isin(B), x["m_a"], np.where(x["m_a"].eq(C2) & x["m_b"].isin(B), x["m_b"], None))
        c2 = pd.notna(bot_side)
        fin = (x["m_kind"] == "final").to_numpy()
        for name, k, jit in variants:
            rng = np.random.default_rng(65)
            keep = ~c2.copy()
            per_bot = {}
            for b in B:
                mb = c2 & (bot_side == b)
                us = np.unique(x.loc[mb, "m_t_start"].to_numpy(float))
                sel = select_starts(us, k, jit, rng)
                kb = mb & x["m_t_start"].isin(sel).to_numpy()
                keep |= kb
                per_bot[b] = dict(c2_final=int((mb & fin).sum()), kept_final=int((kb & fin).sum()))
            od = out / name / f"features/flow/cse-cic-ids2018/{sensor}"
            od.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pandas(x[keep].reset_index(drop=True), preserve_index=False), od / f"{DAY}.parquet")
            tot = {kk: sum(v[kk] for v in per_bot.values()) for kk in ("c2_final", "kept_final")}
            rep["counts"][f"{sensor}/{name}"] = dict(rows_in=int(len(x)), rows_out=int(keep.sum()), **tot, per_bot=per_bot)
            print(f"{sensor:<8} {name:<5} C2 final akış {tot['c2_final']:>7} -> {tot['kept_final']:>6}  "
                  f"(satır {len(x)} -> {int(keep.sum())})", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "thin_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(f"rapor: {out / 'thin_report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
