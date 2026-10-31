#!/usr/bin/env python3
"""Sonu yarım kalmış (truncated) klasik libpcap dosyalarını tespit eder; istenirse son geçerli pakete kadar kırpar.

Zeek, son paketi yarım olan dosyada "truncated dump file" ile FATAL çıkar (log'lar eksik kalır); NFStream ise
o noktaya kadar okuyup sessizce bitirir. Kırpma sadece AÇILMIŞ kopyalara uygulanır (ham zip dokunulmaz).

Kullanım:
  python3 -I scripts/pcap_trim_truncated.py <pcap> [<pcap> ...]            # sadece rapor (dry-run)
  python3 -I scripts/pcap_trim_truncated.py --apply <pcap> [<pcap> ...]    # yerinde kırp (truncate)
Çıktı: dosya başına bir JSON satırı (status: ok | truncated | trimmed | corrupt_mid | not_pcap).
"corrupt_mid": geçersiz kayıt dosyanın sonundan uzakta (>1 MB) → otomatik kırpılmaz, elle bakılmalı.
"""
import json
import os
import struct
import sys

MAGIC = {b"\xd4\xc3\xb2\xa1": "<", b"\xa1\xb2\xc3\xd4": ">",       # mikrosaniye
         b"\x4d\x3c\xb2\xa1": "<", b"\xa1\xb2\x3c\x4d": ">"}       # nanosaniye
MAX_TAIL_LOSS = 1 << 20  # 1 MB: bundan fazla veri kaybedilecekse otomatik kırpma yok


def scan(path):
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        gh = f.read(24)
        if len(gh) < 24 or gh[:4] not in MAGIC:
            return dict(status="not_pcap", size=size)
        e = MAGIC[gh[:4]]
        snap = struct.unpack(e + "I", gh[16:20])[0] or 262144
        pos, n = 24, 0
        while True:
            rh = f.read(16)
            if len(rh) == 0:
                return dict(status="ok", size=size, valid_end=pos, packets=n)
            if len(rh) < 16:
                break
            incl = struct.unpack(e + "I", rh[8:12])[0]
            if incl > max(snap, 262144) or pos + 16 + incl > size:
                break
            f.seek(incl, 1)
            pos += 16 + incl
            n += 1
    lost = size - pos
    return dict(status="truncated" if lost <= MAX_TAIL_LOSS else "corrupt_mid", size=size, valid_end=pos,
                packets=n, lost_bytes=lost, valid_pct=round(100 * pos / size, 4))


def main(argv):
    apply = "--apply" in argv
    files = [a for a in argv if a != "--apply"]
    rc = 0
    for p in files:
        r = scan(p)
        if r["status"] == "truncated" and apply:
            os.truncate(p, r["valid_end"])
            r["status"] = "trimmed"
        if r["status"] in ("corrupt_mid", "not_pcap"):
            rc = 3
        print(json.dumps(dict(file=p, **r)))
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
