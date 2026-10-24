#!/usr/bin/env python3
"""NFStream ile tek bir PCAP/pcapng dosyasından akış çıkarır ve Parquet'e yazar.

Kullanım (konteyner içinde çalıştırılması öngörülür; bkz. scripts/run_nfstream.sh):
  python -I run_nfstream.py <pcap> <out.parquet> [--idle 120] [--active 300] [--meters 0]

K21: active_timeout ara kayıt aralığı Zeek conn_long ile eşleştirilir (varsayılan 300 sn).
NFStream active_timeout'ta akışı KESER ve yeni segment başlatır (Zeek'te kümülatif anlık görüntü).
Parametreler ve sürüm Parquet şema metadata'sına yazılır.
"""
import argparse
import json
import os
import pathlib
import sys
import tempfile
import time

import nfstream
import pyarrow as pa
import pyarrow.parquet as pq
from nfstream import NFStreamer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pcap")
    ap.add_argument("out")
    ap.add_argument("--idle", type=int, default=120)
    ap.add_argument("--active", type=int, default=300)
    ap.add_argument("--meters", type=int, default=0, help="0 = otomatik (çekirdek sayısı)")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    params = dict(source=os.path.abspath(a.pcap), decode_tunnels=True, bpf_filter=None, promiscuous_mode=True,
                  snapshot_length=1536, idle_timeout=a.idle, active_timeout=a.active, accounting_mode=0,
                  udps=None, n_dissections=20, statistical_analysis=True, splt_analysis=0,
                  n_meters=a.meters, performance_report=0, system_visibility_mode=0)
    t0 = time.time()
    with tempfile.TemporaryDirectory(dir=out.parent) as td:  # to_pandas geçici CSV'yi cwd'ye yazar
        cwd = os.getcwd()
        os.chdir(td)
        try:
            df = NFStreamer(**params).to_pandas()
        finally:
            os.chdir(cwd)
    meta = {"nfstream_version": nfstream.__version__,
            "params": json.dumps({k: v for k, v in params.items() if k != "source"}),
            "source": os.path.basename(a.pcap)}
    table = pa.Table.from_pandas(df, preserve_index=False)
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), **{k: str(v) for k, v in meta.items()}})
    tmp = out.with_name(out.name + ".tmp")
    pq.write_table(table, tmp, compression="zstd", row_group_size=1_000_000)
    tmp.replace(out)
    first = df.bidirectional_first_seen_ms.min() if len(df) else None
    last = df.bidirectional_last_seen_ms.max() if len(df) else None
    print(json.dumps(dict(ok=True, flows=len(df), cols=df.shape[1], first_ms=None if first is None else int(first),
                          last_ms=None if last is None else int(last), seconds=round(time.time() - t0, 1),
                          out=str(out))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
