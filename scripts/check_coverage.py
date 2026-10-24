#!/usr/bin/env python3
"""Sensör çıktısının zaman kapsamını referans aralıkla (CNS2022 _summary.json: ts_min/ts_max) karşılaştırır.

Kullanım:
  check_coverage.py <parquet> <sütun[,sütun_max]> <s|ms> <cns_summary.json> <cns_dosya_adı> [--min 0.99]
Örnek:
  check_coverage.py conn.parquet ts s /data/labels/source/cns2022/2017/_summary.json monday.csv
  check_coverage.py Monday.parquet bidirectional_first_seen_ms,bidirectional_last_seen_ms ms ... monday.csv
Çıkış kodu: 0 = geçti, 3 = kapsam yetersiz (ör. sensörün dosyayı sessizce yarıda bırakması).
"""
import argparse
import datetime as dt
import json
import sys

import pyarrow.compute as pc
import pyarrow.parquet as pq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("cols")
    ap.add_argument("unit", choices=["s", "ms"])
    ap.add_argument("summary")
    ap.add_argument("key")
    ap.add_argument("--min", type=float, default=0.99)
    a = ap.parse_args()
    cmin, _, cmax = a.cols.partition(",")
    cmax = cmax or cmin
    t = pq.read_table(a.parquet, columns=sorted({cmin, cmax}))
    k = 1.0 if a.unit == "s" else 1e-3
    lo = pc.min(t[cmin]).as_py() * k
    hi = pc.max(t[cmax]).as_py() * k
    ref = json.load(open(a.summary))[a.key]
    rlo = dt.datetime.fromisoformat(ref["ts_min"]).timestamp()
    rhi = dt.datetime.fromisoformat(ref["ts_max"]).timestamp()
    cov = max(0.0, min(hi, rhi) - max(lo, rlo)) / (rhi - rlo)
    iso = lambda x: dt.datetime.fromtimestamp(x, dt.timezone.utc).strftime("%H:%M:%S")
    ok = cov >= a.min
    print(json.dumps(dict(ok=ok, coverage=round(cov, 4), rows=t.num_rows, sensor=[iso(lo), iso(hi)],
                          reference=[iso(rlo), iso(rhi)], file=a.parquet)))
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
