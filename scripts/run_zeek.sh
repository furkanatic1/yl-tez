#!/usr/bin/env bash
# Zeek'i tek bir PCAP/pcapng için konteynerde çalıştırır (ağ kapalı, PCAP salt okunur).
# Kullanım: scripts/run_zeek.sh <pcap> <çıktı_dizini>
# Ayarlar: configs/zeek/yltez.zeek + third_party/zeek-long-connections (K21)
set -euo pipefail
ZEEK_IMG="zeek/zeek@sha256:70733f4e540ba1608e37e00c6a93d009f79734262c9ec2ba09d90aa9abc16de5"
[ $# -eq 2 ] || { echo "Kullanım: $0 <pcap> <çıktı_dizini>" >&2; exit 2; }
pcap=$(readlink -f "$1"); out=$(readlink -m "$2"); repo=$(cd "$(dirname "$0")/.." && pwd)
[ -f "$pcap" ] || { echo "PCAP yok: $pcap" >&2; exit 1; }
mkdir -p "$out"
t0=$(date +%s)
docker run --rm --network none --user "$(id -u):$(id -g)" --cpus 1 --memory "${ZEEK_MEM:-12g}" \
  -v "$(dirname "$pcap")":/pcap:ro -v "$repo":/yl:ro -v "$out":/out -w /out "$ZEEK_IMG" \
  zeek -C -r "/pcap/$(basename "$pcap")" \
       /yl/third_party/zeek-long-connections/scripts /yl/configs/zeek/yltez.zeek \
  > "$out/zeek.stdout" 2> "$out/zeek.stderr" || { echo "HATA zeek ($pcap), bkz. $out/zeek.stderr" >&2; exit 1; }
printf '{"pcap":"%s","image":"%s","seconds":%d}\n' "$pcap" "$ZEEK_IMG" $(( $(date +%s) - t0 )) > "$out/_run.json"
echo "OK zeek $(basename "$pcap") -> $out ($(( $(date +%s) - t0 )) sn)"
