#!/usr/bin/env python3
"""K65 T12 (betimsel): etiket aktarımında saldırı çakışma oranı rho'nun dağılımı.

Girdi: /data/labels/transfer/<veri seti>/<sensör>/<gün>.parquet (transfer_labels.py, CNS2022; *_cicorig dizinleri hariç).
rho yalnız en az bir CNS akışıyla eşleşen kayıtlarda tanımlı; saldırı eşleşmesi olan kayıt = rho > 0.
Raporlanan (veri seti × sensör, günler birleşik):
  eslesen          : en az bir CNS akışıyla eşleşen kayıt
  saldiri_temasli  : rho > 0
  rho_1            : rho = 1 (yalnız saldırı akışlarıyla eşleşme)
  rho_05_1         : 0,5 <= rho < 1 (karışık, saldırı sayılır; tek aile ise)
  rho_0_05         : 0 < rho < 0,5 (karışık, belirsiz)
  cok_aile         : rho >= 0,5 ama birden fazla saldırı ailesi (belirsiz)
  n1_pay           : eşleşen kayıtlarda tek CNS akışıyla eşleşme payı
  esik_duyarli     : rho, 0,5 eşiğinin ±0,1 yakınında (eşik seçiminin değiştirebileceği kayıtlar)
Kullanım: .venv/bin/python -u -I scripts/k65_rho.py
Çıktı: ekrana tablo + /data/results/k65/rho_dagilimi.csv
"""
import glob
import os
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))


def main():
    rows = []
    for ds in sorted(p.name for p in (ROOT / "labels/transfer").iterdir() if p.is_dir()):
        for sensor in ("zeek", "nfstream"):
            fs = sorted(glob.glob(str(ROOT / "labels/transfer" / ds / sensor / "*.parquet")))
            if not fs:
                continue
            x = pd.concat([pd.read_parquet(f, columns=["cls", "rho", "n"]) for f in fs], ignore_index=True)
            m = x[x["n"] > 0]
            r = m["rho"].astype(float).to_numpy()
            atk = r > 0
            ra = r[atk]
            rows.append(dict(
                veri_seti=ds, sensor=sensor, gun=len(fs), kayit=len(x), eslesen=len(m), saldiri_temasli=int(atk.sum()),
                rho_1=float((ra == 1).mean()) if len(ra) else np.nan,
                rho_05_1=float(((ra >= 0.5) & (ra < 1)).mean()) if len(ra) else np.nan,
                rho_0_05=float((ra < 0.5).mean()) if len(ra) else np.nan,
                cok_aile=int(((m["cls"] == "uncertain") & (m["rho"] >= 0.5)).sum()),
                n1_pay=float((m["n"] == 1).mean()) if len(m) else np.nan,
                esik_duyarli=float((np.abs(ra - 0.5) <= 0.1).mean()) if len(ra) else np.nan,
                rho_q10=float(np.quantile(ra[ra < 1], 0.1)) if (ra < 1).any() else np.nan,
                rho_q50=float(np.quantile(ra[ra < 1], 0.5)) if (ra < 1).any() else np.nan,
                rho_q90=float(np.quantile(ra[ra < 1], 0.9)) if (ra < 1).any() else np.nan))
    D = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print("rho: saldırı çakışma süresi / toplam eşleşen çakışma süresi (K20r). Paylar saldırı temaslı kayıtlar içinde;")
    print("q10/q50/q90: rho < 1 olan karışık kayıtlarda.\n")
    print(D.round(4).to_string(index=False))
    od = ROOT / "results/k65"
    od.mkdir(parents=True, exist_ok=True)
    D.to_csv(od / "rho_dagilimi.csv", index=False)
    print(f"\n-> {od / 'rho_dagilimi.csv'}")


if __name__ == "__main__":
    main()
