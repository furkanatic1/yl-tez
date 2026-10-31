#!/usr/bin/env python3
"""2018 açılmış PCAP'lerde Zeek'in okuyamadığı dosyaları düzeltir (K31) ve düzeltilen dosyaların sensör
çıktılarını siler (process_2018.sh yeniden çalışınca sadece bunları işler).

  sonu yarım (truncated)   -> pcap_trim_truncated.py --apply   (son yarım paket atılır)
  ortası bozuk (corrupt_mid) -> pcap_repair.py --replace        (pcapfix -d + düzeltilen paketler atılır)

Kullanım: python3 -I scripts/fix_2018_pcaps.py <liste.txt>    (satır başına bir açılmış PCAP yolu)
Kayıt: /data/interim/pcap2018/fix_<zaman>.jsonl
"""
import datetime as dt
import json
import pathlib
import shutil
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
ZOUT = pathlib.Path("/data/interim/zeek/cse-cic-ids2018")
NOUT = pathlib.Path("/data/interim/nfstream/cse-cic-ids2018")


def run(script, *args):
    r = subprocess.run([sys.executable, "-I", str(REPO / "scripts" / script), *args], capture_output=True, text=True)
    lines = [l for l in r.stdout.splitlines() if l.startswith("{")]
    return json.loads(lines[-1]) if lines else dict(status="script_error", stderr=r.stderr[-300:])


def main():
    files = [l.rstrip("\n") for l in open(sys.argv[1]) if l.strip()]
    log = pathlib.Path("/data/interim/pcap2018") / f"fix_{dt.datetime.now(dt.timezone.utc):%Y%m%d_%H%M}.jsonl"
    counts = {}
    with open(log, "w") as out:
        for f in files:
            p = pathlib.Path(f)
            st = run("pcap_trim_truncated.py", f)
            if st["status"] == "truncated":
                res = run("pcap_trim_truncated.py", "--apply", f)
            elif st["status"] == "corrupt_mid":
                res = run("pcap_repair.py", "--replace", f)
                res["valid_pct_before"] = st.get("valid_pct")
            else:
                res = dict(file=f, status="skip_" + st["status"])
            if res["status"] in ("trimmed", "replaced"):
                day, name = p.parent.parent.name, p.name
                shutil.rmtree(ZOUT / day / name, ignore_errors=True)
                for suf in (".parquet", ".json", ".stderr"):
                    (NOUT / day / (name + suf)).unlink(missing_ok=True)
                res["outputs_removed"] = True
            counts[res["status"]] = counts.get(res["status"], 0) + 1
            out.write(json.dumps(res) + "\n")
            out.flush()
            print(f"{res['status']:<14} {p.parent.parent.name}/{p.name}", flush=True)
    print("ÖZET:", counts, "kayıt:", log)
    return 0 if set(counts) <= {"trimmed", "replaced"} else 3


if __name__ == "__main__":
    sys.exit(main())
