#!/usr/bin/env python3
"""K65 A9 (BETİMSEL; sapma kaydı 2026-12-12): telemetri hacmi ve offline işleme hızı.

Ağ dergisi okuru için: sensörün ürettiği kayıt hacmi, akış ↔ host penceresi telemetrisinin büyüklüğü ve sensörlerin
offline işleme süresi. Yeni hesap yok; mevcut dosyaların meta verisi ve sensör çalışma kayıtları okunur.
  pcap_gb        : ham PCAP boyutu (2017: /data/raw; 2018: Zeek çalışma kaydındaki PCAP yolu hâlâ varsa, yoksa boş)
  zeek_s / nf_s  : sensör çalışma süresi (Zeek _run.json "seconds"; NFStream çıktı JSON'u "seconds"; 2018'de makine
                   başına sürelerin toplamı = tek çekirdek eşdeğeri)
  sensor_rows    : sensör çıktısındaki kayıt sayısı (Zeek conn / NFStream akış)
  flow_rows, flow_mb   : akış öznitelik tablosu (Parquet) satır ve boyut
  win_rows, win_mb     : host penceresi öznitelik tablosu (W=300) satır ve boyut; win_hosts: farklı iç host
  hours          : pencere tablosunda gözlenen farklı dakika / 60
Kullanım: .venv/bin/python -u -I scripts/k65_telemetry.py [--out k65]
Çıktı: /data/results/<out>/telemetry.csv
"""
import argparse
import glob
import json
import os
import pathlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
DAYS = {"cic2017": ["Monday-WorkingHours", "Tuesday-WorkingHours", "Wednesday-workingHours", "Thursday-WorkingHours",
                    "Friday-WorkingHours"],
        "cic2018": ["Wednesday-28-02-2018", "Thursday-01-03-2018", "Friday-02-03-2018"]}
DIR = {"cic2017": "cic-ids2017", "cic2018": "cse-cic-ids2018"}


def nrows(p):
    try:
        return pq.ParquetFile(p).metadata.num_rows
    except Exception:  # noqa: BLE001
        return np.nan


def mb(p):
    try:
        return os.path.getsize(p) / 1e6
    except OSError:
        return np.nan


def read_json(p):
    try:
        t = pathlib.Path(p).read_text().strip().splitlines()
        return json.loads(t[-1]) if t else {}
    except Exception:  # noqa: BLE001
        return {}


def zeek_runs(ds, day):
    base = ROOT / f"interim/zeek/{DIR[ds]}/{day}"
    files = glob.glob(str(base / "**/_run.json"), recursive=True)
    secs, pc = 0.0, 0.0
    pc_ok = True
    for f in files:
        j = read_json(f)
        secs += float(j.get("seconds", 0) or 0)
        p = j.get("pcap")
        if p and os.path.exists(p):
            pc += os.path.getsize(p)
        else:
            pc_ok = False
    return (secs if files else np.nan), (pc / 1e9 if files and pc_ok else np.nan), len(files)


def nf_seconds(ds, day):
    base = ROOT / f"interim/nfstream/{DIR[ds]}"
    files = [str(base / f"{day}.json")] if ds == "cic2017" else glob.glob(str(base / day / "*.json"))
    files = [f for f in files if os.path.exists(f)]
    s = sum(float(read_json(f).get("seconds", 0) or 0) for f in files)
    return s if files else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="k65")
    a = ap.parse_args()
    od = ROOT / "results" / a.out
    od.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds, days in DAYS.items():
        for day in days:
            zs, zpc, zn = zeek_runs(ds, day)
            pcap_gb = mb(ROOT / f"raw/{DIR[ds]}/{day}.pcap") / 1e3 if ds == "cic2017" else zpc
            for sensor in ("zeek", "nfstream"):
                if sensor == "zeek":
                    srows = nrows(ROOT / f"interim/zeek/{DIR[ds]}/{day}/parquet/conn.parquet")
                    secs = zs
                else:
                    srows = nrows(ROOT / f"interim/nfstream/{DIR[ds]}/{day}.parquet")
                    secs = nf_seconds(ds, day)
                fp = ROOT / f"features/flow/{DIR[ds]}/{sensor}/{day}.parquet"
                wp = ROOT / f"features/window/{DIR[ds]}/{sensor}/{day}_W300.parquet"
                hours, hosts = np.nan, np.nan
                try:
                    w = pq.read_table(wp, columns=["m_host", "m_end"]).to_pandas()
                    hours = np.unique(np.floor(w["m_end"].to_numpy(float) / 60.0)).size / 60.0
                    hosts = w["m_host"].nunique()
                except Exception:  # noqa: BLE001
                    pass
                rows.append(dict(ds=ds, day=day, sensor=sensor, pcap_gb=pcap_gb, sensor_s=secs, zeek_files=zn,
                                 sensor_rows=srows, flow_rows=nrows(fp), flow_mb=mb(fp), win_rows=nrows(wp), win_mb=mb(wp),
                                 win_hosts=hosts, hours=hours))
    T = pd.DataFrame(rows)
    T["pcap_MBps"] = T["pcap_gb"] * 1e3 / T["sensor_s"]
    T["flow_rows_h"] = T["flow_rows"] / T["hours"]
    T["win_rows_h"] = T["win_rows"] / T["hours"]
    T["win_flow_satir_orani"] = T["win_rows"] / T["flow_rows"]
    T.to_csv(od / "telemetry.csv", index=False)
    pd.set_option("display.width", 230)
    pd.set_option("display.max_columns", 30)
    print("*** BETİMSEL (K65 A9) ***\n== Telemetri hacmi ve offline işleme ==")
    print(T.round(3).to_string(index=False))
    g = T.groupby(["ds", "sensor"])[["pcap_MBps", "flow_rows_h", "win_rows_h", "win_flow_satir_orani"]].median().round(3)
    print("\n== Medyan (gün) ==")
    print(g.to_string())
    print(f"\nDosya: {od / 'telemetry.csv'}")


if __name__ == "__main__":
    main()
