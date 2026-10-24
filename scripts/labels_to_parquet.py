#!/usr/bin/env python3
"""Etiket kaynaklarını (CNS2022 ve CIC orijinal) zip içinden, diske açmadan, akış halinde Parquet'e çevirir.

Kullanım (proje kökünden):
  uv run python scripts/labels_to_parquet.py              # üç işi de çalıştırır
  uv run python scripts/labels_to_parquet.py cns2017      # tek iş (cns2017 | cns2018 | cic2017)
  uv run python scripts/labels_to_parquet.py --force      # var olan çıktıların üzerine yazar

Çıktı: /data/labels/source/{cns2022/2017, cns2022/2018, cic-original/2017}/<dosya>.parquet
       + her dizinde _summary.json (satır sayıları, etiket dağılımı, zaman aralığı,
         saat histogramı, saldırı pencereleri ve saldırı IP'leri)

Sadece etiket aktarımı için gereken sütunlar tutulur (anahtarlar, zaman, süre, paket sayıları, etiket).
Kanonik şema: src_row_id, flow_id, src_ip, src_port, dst_ip, dst_port, proto, ts_raw, duration_us,
fwd_pkts, bwd_pkts, [icmp_code, icmp_type], label, [attempted_cat], row_idx, [ts_start_us, ts_end_us]
ts_*_us: UTC epoch mikrosaniye (sadece CNS2022; CIC orijinal timestamp'i yerel saat ve dakika
çözünürlüklü olduğu için ham bırakılır ve ayrı adımda çözülür).
"""
import argparse
import datetime as dt
import json
import os
import pathlib
import sys
import time
import zipfile
from collections import Counter, defaultdict

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

RAW = pathlib.Path(os.environ.get("YL_RAW_LABELS", "/data/raw/labels"))   # test için değiştirilebilir
OUT = pathlib.Path(os.environ.get("YL_LABELS_OUT", "/data/labels/source"))
JOBS = {
    "cns2017": dict(zip=RAW / "cns2022/CICIDS2017_improved.zip", members=None,
                    out=OUT / "cns2022/2017", enc=["utf8"], kind="cns"),
    "cns2018": dict(zip=RAW / "cns2022/CSECICIDS2018_improved.zip",
                    members={"Wednesday-28-02-2018.csv", "Thursday-01-03-2018.csv", "Friday-02-03-2018.csv"},
                    out=OUT / "cns2022/2018", enc=["utf8"], kind="cns"),
    # CIC orijinal: Web Attack etiketlerindeki 0x96 baytı cp1252'de "–"; olmazsa latin-1
    "cic2017": dict(zip=RAW / "cic-original/2017/GeneratedLabelledFlows.zip", members=None,
                    out=OUT / "cic-original/2017", enc=["cp1252", "latin-1"], kind="cic"),
}
# kaynak sütun adı -> (kanonik ad, tip)
COLMAP = {
    "id": ("src_row_id", pa.int64()),
    "Flow ID": ("flow_id", pa.string()),
    "Src IP": ("src_ip", pa.string()), "Source IP": ("src_ip", pa.string()),
    "Src Port": ("src_port", pa.int64()), "Source Port": ("src_port", pa.int64()),
    "Dst IP": ("dst_ip", pa.string()), "Destination IP": ("dst_ip", pa.string()),
    "Dst Port": ("dst_port", pa.int64()), "Destination Port": ("dst_port", pa.int64()),
    "Protocol": ("proto", pa.int64()),
    "Timestamp": ("ts_raw", pa.string()),
    "Flow Duration": ("duration_us", pa.int64()),
    "Total Fwd Packet": ("fwd_pkts", pa.int64()), "Total Fwd Packets": ("fwd_pkts", pa.int64()),
    "Total Bwd packets": ("bwd_pkts", pa.int64()), "Total Backward Packets": ("bwd_pkts", pa.int64()),
    "ICMP Code": ("icmp_code", pa.int64()), "ICMP Type": ("icmp_type", pa.int64()),
    "Label": ("label", pa.string()),
    "Attempted Category": ("attempted_cat", pa.int64()),
}
REQUIRED = {"Flow ID", "Timestamp", "Label", "Flow Duration"}


def header(zf, member, enc):
    with zf.open(member) as f:
        line = f.readline().decode(enc).lstrip("﻿").rstrip("\r\n")
    names, seen = [], Counter()
    for raw in line.split(","):
        n = raw.strip()
        seen[n] += 1
        names.append(n if seen[n] == 1 else f"{n}.{seen[n] - 1}")  # CIC'de yinelenen sütun adları var
    return names


def vc(arr, counter):
    for d in pc.value_counts(arr).to_pylist():
        counter[d["values"]] += d["counts"]


def iso(us):
    return None if us is None else dt.datetime.fromtimestamp(us / 1e6, dt.timezone.utc).isoformat()


def convert_one(job, zf, member, enc, dst):
    names = header(zf, member, enc)
    keep = [n for n in names if n in COLMAP]
    miss = REQUIRED - set(keep)
    if miss:
        raise SystemExit(f"HATA {member}: zorunlu sütun yok: {sorted(miss)}")
    bad = [0]

    def on_bad(_row):
        bad[0] += 1
        return "skip"

    ro = pacsv.ReadOptions(column_names=names, skip_rows=1, block_size=64 << 20, encoding=enc)
    po = pacsv.ParseOptions(invalid_row_handler=on_bad)
    co = pacsv.ConvertOptions(include_columns=keep, column_types={n: COLMAP[n][1] for n in keep},
                              strings_can_be_null=True,
                              null_values=["", "NaN", "nan", "Infinity", "-Infinity", "inf", "-inf"])
    st = dict(rows_in=0, rows_out=0)
    labels, attempted, hours = Counter(), Counter(), Counter()
    ip_src, ip_dst = Counter(), Counter()
    win = defaultdict(lambda: [None, None, 0])  # label -> [min_start, max_end, n]
    tsmin = tsmax = None
    tmp = dst.with_name(dst.name + ".tmp")
    writer, row_base = None, 0
    with zf.open(member) as f:
        reader = pacsv.open_csv(f, read_options=ro, parse_options=po, convert_options=co)
        for batch in reader:
            t = pa.Table.from_batches([batch])
            t = t.rename_columns([COLMAP[c][0] for c in t.column_names])
            n = t.num_rows
            t = t.append_column("row_idx", pa.array(range(row_base, row_base + n), pa.int64()))
            row_base += n
            st["rows_in"] += n
            t = t.filter(pc.and_(pc.is_valid(t["flow_id"]), pc.is_valid(t["label"])))  # boş satırlar
            if t.num_rows == 0:
                continue
            vc(t["label"], labels)
            is_att = pc.not_equal(t["label"], "BENIGN")
            if job["kind"] == "cns":
                # Timestamp UTC (PCAP ile hizalı, 24 Ekim teyidi); naive cast = UTC duvar saati
                tsu = pc.cast(pc.cast(t["ts_raw"], pa.timestamp("us")), pa.int64())
                t = t.append_column("ts_start_us", tsu)
                t = t.append_column("ts_end_us", pc.add(tsu, pc.fill_null(t["duration_us"], 0)))
                mm = pc.min_max(tsu).as_py()
                tsmin = mm["min"] if tsmin is None else min(tsmin, mm["min"])
                tsmax = mm["max"] if tsmax is None else max(tsmax, mm["max"])
                vc(t["attempted_cat"], attempted)
                is_att = pc.and_(is_att, pc.equal(pc.fill_null(t["attempted_cat"], -1), -1))
                a = t.filter(is_att)
                if a.num_rows:
                    g = a.group_by("label").aggregate([("ts_start_us", "min"), ("ts_end_us", "max"),
                                                       ("ts_start_us", "count")])
                    for r in g.to_pylist():
                        w = win[r["label"]]
                        w[0] = r["ts_start_us_min"] if w[0] is None else min(w[0], r["ts_start_us_min"])
                        w[1] = r["ts_end_us_max"] if w[1] is None else max(w[1], r["ts_end_us_max"])
                        w[2] += r["ts_start_us_count"]
            else:
                h = pc.struct_field(pc.extract_regex(t["ts_raw"], r" (?P<h>\d{1,2}):"), [0])
                vc(h, hours)
                a = t.filter(is_att)
            if a.num_rows:
                vc(a["src_ip"], ip_src)
                vc(a["dst_ip"], ip_dst)
            if writer is None:
                dst.parent.mkdir(parents=True, exist_ok=True)
                writer = pq.ParquetWriter(tmp, t.schema, compression="zstd")
            writer.write_table(t, row_group_size=1_000_000)
            st["rows_out"] += t.num_rows
    if writer is None:
        raise SystemExit(f"HATA {member}: hiç satır yazılmadı")
    writer.close()
    tmp.replace(dst)
    st.update(bad_rows=bad[0], dropped_empty=st["rows_in"] - st["rows_out"], encoding=enc,
              labels=dict(labels.most_common()))
    if job["kind"] == "cns":
        st.update(ts_min=iso(tsmin), ts_max=iso(tsmax),
                  attempted_cat=dict(sorted((str(k), v) for k, v in attempted.items())),
                  attack_windows={k: dict(first=iso(v[0]), last_end=iso(v[1]), flows=v[2])
                                  for k, v in sorted(win.items(), key=lambda kv: kv[1][0])})
    else:
        st.update(hour_hist=dict(sorted(((k, v) for k, v in hours.items() if k is not None),
                                        key=lambda kv: int(kv[0]))))
    st["attack_ips"] = {ip: dict(as_src=ip_src.get(ip, 0), as_dst=ip_dst.get(ip, 0))
                        for ip in sorted(set(ip_src) | set(ip_dst),
                                         key=lambda x: -(ip_src.get(x, 0) + ip_dst.get(x, 0)))}
    return st


def run(name, force):
    job = JOBS[name]
    zf = zipfile.ZipFile(job["zip"])
    members = [m for m in zf.namelist() if m.lower().endswith(".csv")
               and (job["members"] is None or pathlib.PurePosixPath(m).name in job["members"])]
    if job["members"] and len(members) != len(job["members"]):
        raise SystemExit(f"HATA {name}: beklenen dosyalar bulunamadı: {job['members']} / {members}")
    summ_path = job["out"] / "_summary.json"
    summary = json.loads(summ_path.read_text()) if summ_path.exists() else {}
    for m in sorted(members):
        dst = job["out"] / (pathlib.PurePosixPath(m).name.rsplit(".csv", 1)[0] + ".parquet")
        if dst.exists() and not force:
            print(f"ATLA  {dst} (var; --force ile yeniden üret)")
            continue
        t0 = time.time()
        for i, enc in enumerate(job["enc"]):
            try:
                st = convert_one(job, zf, m, enc, dst)
                break
            except (UnicodeDecodeError, pa.ArrowInvalid) as e:
                if i + 1 == len(job["enc"]) or not isinstance(e, UnicodeDecodeError) and "decode" not in str(e).lower():
                    raise
                print(f"UYARI {m}: {enc} ile okunamadı ({e.__class__.__name__}); {job['enc'][i + 1]} deneniyor")
        st["seconds"] = round(time.time() - t0, 1)
        st["parquet_bytes"] = dst.stat().st_size
        summary[pathlib.PurePosixPath(m).name] = st
        summ_path.parent.mkdir(parents=True, exist_ok=True)
        summ_path.write_text(json.dumps(summary, indent=1, ensure_ascii=False))
        extra = (f"{st['ts_min']} → {st['ts_max']}" if "ts_min" in st
                 else f"saatler={','.join(st['hour_hist'])}")
        print(f"OK    {name}:{pathlib.PurePosixPath(m).name}  in={st['rows_in']:,} out={st['rows_out']:,} "
              f"bos={st['dropped_empty']:,} bozuk={st['bad_rows']:,} etiket={len(st['labels'])} "
              f"{extra}  {st['seconds']} sn")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="*", help=f"işler: {', '.join(JOBS)} (boş = hepsi)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    a.jobs = a.jobs or list(JOBS)
    if set(a.jobs) - set(JOBS):
        ap.error(f"bilinmeyen iş: {sorted(set(a.jobs) - set(JOBS))}")
    print(f"pyarrow {pa.__version__} · simd={pa.runtime_info().simd_level} "
          f"(cpu={pa.runtime_info().detected_simd_level})")
    for j in a.jobs:
        run(j, a.force)
    print("TAMAM")


if __name__ == "__main__":
    sys.exit(main())
