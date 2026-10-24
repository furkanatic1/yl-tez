#!/usr/bin/env bash
# NFStream'i tek bir PCAP/pcapng için konteynerde çalıştırır (ağ kapalı, PCAP ve betikler salt okunur).
# Kullanım: scripts/run_nfstream.sh <pcap> <out.parquet> [--idle 120] [--active 300]
set -euo pipefail
NF_IMG="${NF_IMG:-yl-nfstream:6.6.0}"
[ $# -ge 2 ] || { echo "Kullanım: $0 <pcap> <out.parquet> [ek argümanlar]" >&2; exit 2; }
pcap=$(readlink -f "$1"); out=$(readlink -m "$2"); shift 2
repo=$(cd "$(dirname "$0")/.." && pwd)
[ -f "$pcap" ] || { echo "PCAP yok: $pcap" >&2; exit 1; }
mkdir -p "$(dirname "$out")"
docker run --rm --network none --user "$(id -u):$(id -g)" --cpus 4 --memory 24g --shm-size 2g \
  -v "$(dirname "$pcap")":/pcap:ro -v "$repo/scripts":/scripts:ro -v "$(dirname "$out")":/out \
  "$NF_IMG" python -I /scripts/run_nfstream.py "/pcap/$(basename "$pcap")" "/out/$(basename "$out")" --meters 4 "$@"
