#!/usr/bin/env python3
"""K69 CTU-13 pilotu (KEŞİFSEL): tek gün içinde zaman kesimli bölme (make_splits.py ile aynı biçim, satır sırasına göre).

  test  : t > t_cut  (README: VM'ler yerel 14:19'a kadar enfeksiyonsuz; ilk enfeksiyon 14:24)
  val   : (t_cut − 1800, t_cut] aralığındaki uygun satırlar = tek 30 dk'lık blok; pencerede (sonu − W) blok başından
          önceye taşan satırlar "purged" (ana protokoldeki purge; val_hours = 1 blok × (30 dk − W))
  train : t ≤ t_cut − 1800 olan uygun satırlar
Uygunluk: akış -> benign sınıfı ve m_keep; pencere -> m_attack_n == 0 ve ısınma dışı (m_warmup == False).
Ana protokolden farklar (gün kısa; ısınma sonrası ~80 dk temiz veri): aralıklı bloklar yerine ileri zincir (eğitim önce,
doğrulama sonra); enfeksiyon öncesi VM trafiği eğitime girer (README: temiz); etiket destekli ele geçirme dışlaması yok
(arka plan etiketsiz; B7 temizliksiz eğitime benzer).
t = akış dışa verme anı (m_t_export) | pencere sonu (m_end).
Çıktı: /data/splits/ctu13/<gün>/<sensör>/<gün>_flow.parquet, <gün>_W<W>.parquet; /data/splits/ctu13/splits_report_<gün>.json
Kullanım: .venv/bin/python -I scripts/ctu13_splits.py s09 [--sensors zeek,nfstream]
"""
import argparse
import glob
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
VAL_S = 1800.0


def assign(t, ok, t_cut, W=None):
    sp = np.full(len(t), "excluded", dtype=object)
    rs = np.where(ok, "", "not_eligible").astype(object)
    test = t > t_cut
    val = ~test & (t > t_cut - VAL_S)
    sp[test], rs[test] = "test", ""
    sp[ok & ~test & ~val] = "train"
    sp[ok & val] = "val"
    if W is not None:
        pg = ok & val & ((t - W) < t_cut - VAL_S)
        sp[pg] = "purged"
    return sp, rs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("day")
    ap.add_argument("--sensors", default="zeek")
    a = ap.parse_args()
    meta = json.loads((ROOT / f"labels/ctu13/{a.day}_meta.json").read_text())
    t_cut = float(meta["t_cut"])
    rep = dict(day=a.day, t_cut=t_cut, val_s=VAL_S, counts={})
    for sensor in a.sensors.split(","):
        od = ROOT / f"splits/ctu13/{a.day}/{sensor}"
        od.mkdir(parents=True, exist_ok=True)
        fp = ROOT / f"features/flow/ctu-13/{sensor}/{a.day}.parquet"
        fl = pq.read_table(fp, columns=["m_keep", "m_cls", "m_t_export"]).to_pandas()
        ok = (fl["m_cls"].eq("benign") & fl["m_keep"]).to_numpy()
        sp, rs = assign(fl["m_t_export"].to_numpy(float), ok, t_cut)
        pd.DataFrame({"row": np.arange(len(fl)), "split": sp, "reason": rs}).to_parquet(od / f"{a.day}_flow.parquet", index=False)
        rep["counts"][f"{sensor}/flow"] = pd.Series(sp).value_counts().to_dict()
        for wp in sorted(glob.glob(str(ROOT / f"features/window/ctu-13/{sensor}/{a.day}_W*.parquet"))):
            W = float(pathlib.Path(wp).stem.split("_W")[-1])
            w = pq.read_table(wp, columns=["m_end", "m_attack_n", "m_warmup"]).to_pandas()
            okw = ((w["m_attack_n"] == 0) & ~w["m_warmup"]).to_numpy()
            spw, rsw = assign(w["m_end"].to_numpy(float), okw, t_cut, W=W)
            rsw[(w["m_attack_n"] > 0).to_numpy() & (spw != "test")] = "attack_window"
            pd.DataFrame({"row": np.arange(len(w)), "split": spw, "reason": rsw}).to_parquet(od / f"{a.day}_W{int(W)}.parquet", index=False)
            c = pd.Series(spw).value_counts().to_dict()
            rep["counts"][f"{sensor}/W{int(W)}"] = c
            if (w["m_attack_n"].to_numpy() > 0)[spw != "test"].any():
                print(f"UYARI: {sensor} W{int(W)}: kesimden önce saldırı penceresi var (enfeksiyon zamanlarını denetle)")
    (ROOT / f"splits/ctu13/splits_report_{a.day}.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    for k, v in rep["counts"].items():
        print(f"{k:<16} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
