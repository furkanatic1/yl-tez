#!/usr/bin/env python3
"""Ortası bozuk klasik libpcap dosyalarını onarır (CSE-CIC-IDS2018 Windows makine kayıtları; F2, K31).

Yöntem:
  1. `pcapfix -d` (derin tarama) ile kayıt yapısını onar.
  2. pcapfix'in "CORRECTED" diye raporladığı paketleri AT (başlıkları düzeltilmiş paketlerin içeriği şüpheli:
     pcapfix bozulmanın ASCII-modu FTP aktarımından kaynaklandığını, verinin bozuk olabileceğini uyarıyor).
  3. Sonucu doğrula: kayıt zinciri dosya sonuna kadar geçerli olmalı.
Sadece AÇILMIŞ kopyalara uygulanır; ham zip'e dokunulmaz. Her dosya için bir JSON satırı yazar.

Kullanım:
  python3 -I scripts/pcap_repair.py [--replace] [--workdir DIR] <pcap> [<pcap> ...]
  --replace : doğrulanan sonucu orijinal açılmış dosyanın yerine koy (pcapfix log'u <dosya>.pcapfix.log olarak saklanır)
Ortam: PCAPFIX (varsayılan "pcapfix").
"""
import argparse
import json
import os
import re
import struct
import subprocess
import sys

MAGIC = {b"\xd4\xc3\xb2\xa1": "<", b"\xa1\xb2\xc3\xd4": ">", b"\x4d\x3c\xb2\xa1": "<", b"\xa1\xb2\x3c\x4d": ">"}


def records(path):
    """(index, header16, data) üretir; zincir koparsa ValueError."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        gh = f.read(24)
        if gh[:4] not in MAGIC:
            raise ValueError("pcap değil")
        e = MAGIC[gh[:4]]
        yield 0, gh, None
        pos, i = 24, 0
        while True:
            rh = f.read(16)
            if not rh:
                return
            if len(rh) < 16:
                raise ValueError(f"yarım kayıt başlığı @ {pos}")
            ts, us, incl, orig = struct.unpack(e + "IIII", rh)
            if incl > 262144 or pos + 16 + incl > size:
                raise ValueError(f"geçersiz kayıt @ {pos}")
            data = f.read(incl)
            i += 1
            pos += 16 + incl
            yield i, rh, (ts, e)


def verify(path):
    n, tmin, tmax = 0, None, None
    for i, rh, meta in records(path):
        if i == 0:
            continue
        ts = meta[0]
        n += 1
        tmin = ts if tmin is None else min(tmin, ts)
        tmax = ts if tmax is None else max(tmax, ts)
    return n, tmin, tmax


def drop_packets(src, dst, drop):
    kept = dropped = 0
    with open(src, "rb") as f, open(dst, "wb") as o:
        gh = f.read(24)
        e = MAGIC[gh[:4]]
        o.write(gh)
        i = 0
        while True:
            rh = f.read(16)
            if len(rh) < 16:
                break
            incl = struct.unpack(e + "I", rh[8:12])[0]
            data = f.read(incl)
            i += 1
            if i in drop:
                dropped += 1
                continue
            o.write(rh)
            o.write(data)
            kept += 1
    return kept, dropped


def repair(path, workdir, replace, pcapfix):
    name = os.path.basename(path)
    fixed = os.path.join(workdir, name + ".pcapfix")
    final = os.path.join(workdir, name + ".repaired.pcap")  # .pcap uzantısı: Ubuntu tcpdump AppArmor profili uzantısız dosyayı okumuyor
    for p in (fixed, final):
        if os.path.exists(p):
            os.remove(p)
    r = subprocess.run([pcapfix, "-d", "-o", fixed, path], capture_output=True, text=True, errors="replace")
    log = r.stdout + r.stderr
    if not os.path.exists(fixed):
        return dict(file=path, status="pcapfix_no_output", rc=r.returncode, tail=log[-300:])
    drop = {int(m) for m in re.findall(r"CORRECTED Packet #(\d+)", log)}
    kept, dropped = drop_packets(fixed, final, drop)
    os.remove(fixed)
    try:
        n, tmin, tmax = verify(final)
    except ValueError as ex:
        return dict(file=path, status="verify_failed", error=str(ex))
    res = dict(file=path, status="repaired", pcapfix_rc=r.returncode, corrected=len(drop), kept=kept,
               dropped=dropped, verified_packets=n, ts_min=tmin, ts_max=tmax,
               size_before=os.path.getsize(path), size_after=os.path.getsize(final),
               ascii_ftp_warning="ascii-mode" in log)
    if replace:
        with open(path + ".pcapfix.log", "w") as lf:
            lf.write(log)
        os.replace(final, path)
        res["status"] = "replaced"
    else:
        res["output"] = final
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--replace", action="store_true")
    ap.add_argument("--workdir", default="/data/interim/pcap2018/_repair_tmp")
    a = ap.parse_args()
    os.makedirs(a.workdir, exist_ok=True)
    pcapfix = os.environ.get("PCAPFIX", "pcapfix")
    rc = 0
    for p in a.files:
        res = repair(p, a.workdir, a.replace, pcapfix)
        if res["status"] not in ("repaired", "replaced"):
            rc = 3
        print(json.dumps(res), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
