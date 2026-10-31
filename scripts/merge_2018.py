#!/usr/bin/env python3
"""CSE-CIC-IDS2018: makine başına Zeek/NFStream çıktılarını gün düzeyinde birleştirir ve kalite raporu üretir.

Her kayda iki sütun eklenir:
  src_file   : kaynak PCAP (makine kaydı) adı
  fix_status : "" | "trimmed" | "replaced"  (K31; onarılmış dosyalar duyarlılık analizinde dışlanabilir)
Çıktı:
  Zeek     : /data/interim/zeek/cse-cic-ids2018/<gün>/parquet/<log>.parquet
  NFStream : /data/interim/nfstream/cse-cic-ids2018/<gün>.parquet
  Rapor    : /data/interim/qc/merge_2018_<gün>.json
Rapor içeriği: satır sayıları (Zeek conn, NFStream, CNS2022), kapsam (CNS2022 zaman aralığına göre), ve
makineler arası çift kayıt tahmini (yönsüz 5-tuple + 1 sn'lik zaman kovası, farklı src_file sayısı > 1).

Kullanım: uv run python -I scripts/merge_2018.py [gün ...] [--force]
"""
import argparse
import datetime as dt
import glob
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ZROOT = pathlib.Path("/data/interim/zeek/cse-cic-ids2018")
NROOT = pathlib.Path("/data/interim/nfstream/cse-cic-ids2018")
CNS = pathlib.Path("/data/labels/source/cns2022/2018")
QC = pathlib.Path("/data/interim/qc")
DAYS = ["Wednesday-28-02-2018", "Thursday-01-03-2018", "Friday-02-03-2018"]


def fix_map():
    m = {}
    for f in sorted(glob.glob("/data/interim/pcap2018/fix_*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            if r.get("status") in ("trimmed", "replaced"):
                fp = pathlib.Path(r["file"])
                m[f"{fp.parent.parent.name}/{fp.name}"] = r["status"]  # aynı dosya adı farklı günlerde var
    return m


def unified_schema(paths):
    """Dosyalar arası tip farklarını çözer (ör. NFStream'de tamamen boş sütun bir dosyada double, diğerinde string)."""
    types, order = {}, []
    for p, _ in paths:
        for f in pq.read_schema(p):
            if f.name not in types:
                types[f.name] = set()
                order.append(f.name)
            types[f.name].add(pa.large_string() if f.type == pa.string() else f.type)
    fields = []
    for n in order:
        ts = {t for t in types[n] if t != pa.null()}
        if not ts:
            t = pa.null()
        elif len(ts) == 1:
            t = next(iter(ts))
        elif pa.large_string() in ts:
            t = pa.large_string()
        elif all(pa.types.is_integer(x) or pa.types.is_floating(x) for x in ts):
            t = pa.float64() if any(pa.types.is_floating(x) for x in ts) else pa.int64()
        else:
            t = pa.large_string()
        fields.append(pa.field(n, t))
    return pa.schema(fields)


def conform(c, t):
    c = c.combine_chunks() if isinstance(c, pa.ChunkedArray) else c
    if c.type == t:
        return c
    if pa.types.is_null(c.type) or c.null_count == len(c):
        return pa.nulls(len(c), t)
    if pa.types.is_floating(c.type) and pa.types.is_large_string(t):
        if pc.all(pc.or_kleene(pc.is_null(c), pc.is_nan(c))).as_py():  # tamamen boş (NaN) sütun
            return pa.nulls(len(c), t)
    return c.cast(t)


def merge(paths, out, fixes, meta, day):
    """paths: [(parquet_yolu, src_file)] -> out (tek parquet). Satır sayısını döndürür."""
    if not paths:
        return 0
    base = unified_schema(paths)
    schema = base.append(pa.field("src_file", pa.string())).append(pa.field("fix_status", pa.string()))
    schema = schema.with_metadata(meta)
    tmp = out.with_name(out.name + ".tmp")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with pq.ParquetWriter(tmp, schema, compression="zstd") as w:
        for p, src in paths:
            t = pq.read_table(p)
            cols = [conform(t.column(f.name), f.type) if f.name in t.column_names else pa.nulls(t.num_rows, f.type)
                    for f in base]
            n = t.num_rows
            cols.append(pa.array([src] * n, pa.string()))
            cols.append(pa.array([fixes.get(f"{day}/{src}", "")] * n, pa.string()))
            w.write_table(pa.Table.from_arrays(cols, schema=schema))
            rows += n
    tmp.replace(out)
    return rows


def coverage(lo, hi, ref):
    rlo = dt.datetime.fromisoformat(ref["ts_min"]).timestamp()
    rhi = dt.datetime.fromisoformat(ref["ts_max"]).timestamp()
    return round(max(0.0, min(hi, rhi) - max(lo, rlo)) / (rhi - rlo), 4)


def dup_stats(df, a_ip, a_p, b_ip, b_p, proto, sec):
    """Yönsüz 5-tuple + saniye kovası; aynı anahtarın birden fazla src_file'da görülmesi = çift kayıt adayı."""
    a = df[a_ip].astype(str) + "|" + df[a_p].astype(str)
    b = df[b_ip].astype(str) + "|" + df[b_p].astype(str)
    lo = np.where(a < b, a, b)
    hi = np.where(a < b, b, a)
    key = pd.util.hash_pandas_object(pd.DataFrame({"p": df[proto].astype(str), "lo": lo, "hi": hi, "s": sec}),
                                     index=False)
    g = pd.DataFrame({"k": key.values, "f": df["src_file"].values}).groupby("k")["f"].nunique()
    multi = g[g > 1]
    in_multi = int(pd.Series(key.values).isin(multi.index).sum())
    return dict(rows=int(len(df)), distinct_keys=int(len(g)), keys_multi_file=int(len(multi)),
                rows_in_multi_file_keys=in_multi, est_rows_after_dedup=int(len(g)),
                dup_share=round(1 - len(g) / max(1, len(df)), 4))


def do_day(day, fixes, force):
    t0 = time.time()
    rep = dict(day=day)
    ref = json.load(open(CNS / "_summary.json"))[f"{day}.csv"]
    rep["cns_rows"] = ref["rows_out"]
    meta = {"merged_by": "scripts/merge_2018.py", "day": day}
    # --- Zeek
    zdir = ZROOT / day / "parquet"
    files = sorted(p for p in (ZROOT / day).iterdir() if p.is_dir() and p.name != "parquet")
    logs = sorted({q.stem for f in files for q in (f / "parquet").glob("*.parquet")})
    rep["zeek_files"] = len(files)
    for lg in logs:
        out = zdir / f"{lg}.parquet"
        if out.exists() and not force:
            continue
        paths = [(f / "parquet" / f"{lg}.parquet", f.name) for f in files if (f / "parquet" / f"{lg}.parquet").exists()]
        merge(paths, out, fixes, meta, day)
    conn = pq.read_table(zdir / "conn.parquet",
                         columns=["ts", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p", "proto", "src_file", "fix_status"])
    rep["zeek_conn_rows"] = conn.num_rows
    rep["zeek_coverage"] = coverage(pc.min(conn["ts"]).as_py(), pc.max(conn["ts"]).as_py(), ref)
    df = conn.to_pandas()
    rep["zeek_dup"] = dup_stats(df, "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p", "proto",
                                np.floor(df["ts"]).astype("int64"))
    rep["zeek_rows_from_fixed_files"] = int((df["fix_status"] != "").sum())
    del df, conn
    # --- NFStream
    nout = NROOT / f"{day}.parquet"
    if not nout.exists() or force:
        paths = [(p, p.name[: -len(".parquet")]) for p in sorted((NROOT / day).glob("*.parquet"))]
        merge(paths, nout, fixes, meta, day)
    nf = pq.read_table(nout, columns=["src_ip", "src_port", "dst_ip", "dst_port", "protocol",
                                      "bidirectional_first_seen_ms", "bidirectional_last_seen_ms", "src_file"])
    rep["nfstream_rows"] = nf.num_rows
    rep["nfstream_coverage"] = coverage(pc.min(nf["bidirectional_first_seen_ms"]).as_py() / 1e3,
                                        pc.max(nf["bidirectional_last_seen_ms"]).as_py() / 1e3, ref)
    df = nf.to_pandas()
    rep["nfstream_dup"] = dup_stats(df, "src_ip", "src_port", "dst_ip", "dst_port", "protocol",
                                    (df["bidirectional_first_seen_ms"] // 1000).astype("int64"))
    del df, nf
    # --- CNS2022 aynı yöntemle (tek kaynak; src_file yok -> aynı anahtarın tekrar sayısı)
    cns = pq.read_table(CNS / f"{day}.parquet", columns=["src_ip", "src_port", "dst_ip", "dst_port", "proto",
                                                        "ts_start_us"]).to_pandas()
    cns["src_file"] = cns.index.astype(str)  # her satır ayrı "kaynak": tekrar eden anahtar = aynı akışın kopyası
    rep["cns_dup"] = dup_stats(cns, "src_ip", "src_port", "dst_ip", "dst_port", "proto",
                               (cns["ts_start_us"] // 1_000_000).astype("int64"))
    del cns
    rep["seconds"] = round(time.time() - t0, 1)
    (QC / f"merge_2018_{day}.json").write_text(json.dumps(rep, indent=1))
    zd, nd, cd = rep["zeek_dup"], rep["nfstream_dup"], rep["cns_dup"]
    print(f"== {day}: dosya={rep['zeek_files']}  kapsam zeek={rep['zeek_coverage']} nf={rep['nfstream_coverage']}  ({rep['seconds']} sn)")
    print(f"   satır   CNS={rep['cns_rows']:,}  Zeek={zd['rows']:,}  NF={nd['rows']:,}")
    print(f"   tekil   CNS={cd['distinct_keys']:,}  Zeek={zd['distinct_keys']:,}  NF={nd['distinct_keys']:,}")
    print(f"   çift payı CNS={cd['dup_share']}  Zeek={zd['dup_share']}  NF={nd['dup_share']}  "
          f"(onarılmış dosyalardan Zeek satırı: {rep['zeek_rows_from_fixed_files']:,})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("days", nargs="*")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    QC.mkdir(parents=True, exist_ok=True)
    fixes = fix_map()
    print(f"onarılmış/kırpılmış dosya: {len(fixes)}")
    for d in a.days or DAYS:
        do_day(d, fixes, a.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
