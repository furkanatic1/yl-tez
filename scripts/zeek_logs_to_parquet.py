#!/usr/bin/env python3
"""Zeek ASCII (TSV) loglarını akış halinde Parquet'e çevirir.

Kullanım:
  python -I scripts/zeek_logs_to_parquet.py <zeek_log_dizini> <parquet_dizini> [--logs conn,conn_long,dns]
  (--logs verilmezse dizindeki bütün *.log dosyaları; packet_filter/analyzer/reporter atlanır)

Tip eşlemesi: time/interval/double -> float64 (time = UTC epoch sn), count -> uint64, int/port -> int64,
bool (T/F) -> bool, addr/subnet/string/enum/pattern ve set[...]/vector[...] -> string (ham).
"-" (unset) -> null; "(empty)" ham bırakılır. Parquet şema metadata'sına Zeek başlığı (#path, #open) yazılır.
"""
import argparse
import io
import os
import json
import pathlib
import sys
import time

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

TYPES = {"time": pa.float64(), "interval": pa.float64(), "double": pa.float64(), "count": pa.uint64(),
         "int": pa.int64(), "port": pa.int64(), "bool": pa.bool_()}
SKIP = {"packet_filter", "analyzer", "reporter", "loaded_scripts", "stats", "capture_loss"}


def read_header(path):
    """Zeek başlığını okur; (meta, veri başlangıç bayt ofseti) döndürür."""
    meta, off = {}, 0
    with open(path, "rb") as f:
        for raw in f:
            line = raw.decode("utf-8", "replace").rstrip("\n")
            if not line.startswith("#") or line.startswith("#close"):
                break
            off += len(raw)
            if line.startswith("#separator"):
                meta["separator"] = "\t"
            else:
                k, _, v = line.partition("\t")
                meta[k[1:]] = v
    if "fields" not in meta or "types" not in meta:
        raise ValueError(f"{path}: Zeek başlığı (#fields/#types) yok — JSON log mu?")
    return meta, off


class _Limited(io.RawIOBase):
    """Dosyayı belirli bir bayta kadar okur (sondaki "#close" satırını dışarıda bırakmak için)."""

    def __init__(self, path, start, end):
        self.f, self.left = open(path, "rb"), end - start
        self.f.seek(start)

    def readable(self):
        return True

    def readinto(self, b):
        if self.left <= 0:
            return 0
        n = self.f.readinto(memoryview(b)[: min(len(b), self.left)])
        self.left -= n
        return n

    def close(self):
        self.f.close()
        super().close()


def data_end(path):
    """Sondaki '#close' satırının başlangıç ofseti (yoksa dosya boyu)."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        f.seek(max(0, size - 4096))
        tail = f.read()
    i = tail.rfind(b"\n#close")
    return size if i < 0 else size - len(tail) + i + 1


def convert(src, dst):
    meta, start = read_header(src)
    end = data_end(src)
    fields, types = meta["fields"].split("\t"), meta["types"].split("\t")
    ctypes = {f: TYPES.get(t, pa.string()) for f, t in zip(fields, types)}
    bad = [0]

    def on_bad(_row):  # sütun sayısı tutmayan satırlar
        bad[0] += 1
        return "skip"

    ro = pacsv.ReadOptions(column_names=fields, block_size=64 << 20)
    po = pacsv.ParseOptions(delimiter="\t", quote_char=False, escape_char=False, invalid_row_handler=on_bad)
    co = pacsv.ConvertOptions(column_types=ctypes, null_values=["-"], strings_can_be_null=True,
                              true_values=["T"], false_values=["F"])
    tmp = dst.with_name(dst.name + ".tmp")
    writer, rows = None, 0
    if end > start:
        stream = io.BufferedReader(_Limited(src, start, end), buffer_size=8 << 20)
        reader = pacsv.open_csv(stream, read_options=ro, parse_options=po, convert_options=co)
    else:
        stream, reader = None, []
    for batch in reader:
        if writer is None:
            schema = batch.schema.with_metadata({"zeek_path": meta.get("path", ""), "zeek_open": meta.get("open", ""),
                                                 "zeek_types": json.dumps(dict(zip(fields, types)))})
            writer = pq.ParquetWriter(tmp, schema, compression="zstd")
        writer.write_batch(batch)
        rows += batch.num_rows
    if writer is None:  # boş log: sadece şema
        schema = pa.schema([(f, ctypes[f]) for f in fields])
        writer = pq.ParquetWriter(tmp, schema, compression="zstd")
    writer.close()
    if stream:
        stream.close()
    tmp.replace(dst)
    return rows, bad[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--logs", default="")
    a = ap.parse_args()
    src, dst = pathlib.Path(a.src), pathlib.Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)
    want = [x for x in a.logs.split(",") if x]
    logs = [src / f"{x}.log" for x in want] if want else sorted(p for p in src.glob("*.log") if p.stem not in SKIP)
    summary = {}
    for p in logs:
        if not p.exists():
            print(f"YOK   {p}")
            continue
        t0 = time.time()
        rows, bad = convert(p, dst / f"{p.stem}.parquet")
        summary[p.stem] = dict(rows=rows, bad_rows=bad)
        print(f"OK    {p.stem:<14} satır={rows:>10,} bozuk={bad}  {time.time() - t0:.1f} sn")
    (dst / "_zeek_summary.json").write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
