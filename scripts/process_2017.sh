#!/usr/bin/env bash
# CIC-IDS-2017: ham PCAP'leri Zeek ve NFStream ile işler. Gün gün ilerler; her gün iki sensör paralel
# (Zeek 1 CPU + NFStream 4 CPU, toplam 8 vCPU'nun altında). Tamamlanmış adımları atlar (yeniden çalıştırılabilir).
# Kullanım: scripts/process_2017.sh [Gün ...]   (varsayılan: 5 günün hepsi)
# Çıktı: /data/interim/zeek/cic-ids2017/<Gün>/{logs,parquet}  ·  /data/interim/nfstream/cic-ids2017/<Gün>.parquet
set -uo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
RAW=/data/raw/cic-ids2017
ZOUT=/data/interim/zeek/cic-ids2017
NOUT=/data/interim/nfstream/cic-ids2017
DAYS=("$@")
[ ${#DAYS[@]} -gt 0 ] || DAYS=(Monday-WorkingHours Tuesday-WorkingHours Wednesday-workingHours Thursday-WorkingHours Friday-WorkingHours)
mkdir -p "$ZOUT" "$NOUT"

zeek_day() {
  local d=$1 o="$ZOUT/$1"
  if [ -f "$o/parquet/_zeek_summary.json" ]; then echo "ATLA zeek $d"; return 0; fi
  "$repo/scripts/run_zeek.sh" "$RAW/$d.pcap" "$o/logs" || { echo "HATA zeek $d"; return 1; }
  (cd "$repo" && uv run --frozen python -I scripts/zeek_logs_to_parquet.py "$o/logs" "$o/parquet.tmp") \
    || { echo "HATA zeek->parquet $d"; return 1; }
  rm -rf -- "$o/parquet" && mv -- "$o/parquet.tmp" "$o/parquet" && echo "OK   zeek $d"
}

nf_day() {
  local d=$1 f="$NOUT/$1.parquet"
  if [ -f "$f" ]; then echo "ATLA nfstream $d"; return 0; fi
  "$repo/scripts/run_nfstream.sh" "$RAW/$d.pcap" "$f" > "$NOUT/$d.json" 2> "$NOUT/$d.stderr" \
    || { echo "HATA nfstream $d (bkz. $NOUT/$d.stderr)"; return 1; }
  echo "OK   nfstream $d $(cat "$NOUT/$d.json")"
}

rc=0
for d in "${DAYS[@]}"; do
  [ -f "$RAW/$d.pcap" ] || { echo "PCAP yok: $RAW/$d.pcap"; rc=1; continue; }
  echo "=== $d  $(date -u +%FT%TZ)"
  zeek_day "$d" & zp=$!
  nf_day "$d" & np=$!
  wait "$zp" || rc=1
  wait "$np" || rc=1
done
echo "=== Bitti $(date -u +%FT%TZ) rc=$rc"
df -h /data | tail -1
exit "$rc"
