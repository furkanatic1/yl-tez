#!/usr/bin/env bash
# CSE-CIC-IDS2018: gün gün pcap.zip'i açar ve makine başına PCAP'leri (~440 dosya/gün) Zeek ve NFStream ile
# paralel işler. Yeniden çalıştırılabilir: tamamlanmış dosyalar atlanır.
# Kullanım: JOBS=3 scripts/process_2018.sh [Gün ...]   (varsayılan: 3 gün; JOBS = sensör başına paralel iş)
# CPU: 2 x JOBS (varsayılan 6 / 8 vCPU). Disk: açılmış PCAP'ler ~182 GB; açmadan önce %85 sınırı kontrol edilir.
# Çıktı: /data/interim/{zeek,nfstream}/cse-cic-ids2018/<Gün>/<dosya>  (Zeek: sadece parquet tutulur, TSV silinir)
# Not: Makineler arası trafik iki makinenin kaydında da bulunabilir; tekilleştirme F3'te (kaynak dosya adı korunur).
set -uo pipefail
# Aynı anda ikinci bir kopya çalışmasın (aynı dizine eş zamanlı yazma = bozuk çıktı)
mkdir -p /data/interim
exec 9> /data/interim/.process_2018.lock
flock -n 9 || { echo "HATA: başka bir process_2018.sh zaten çalışıyor (kilit: /data/interim/.process_2018.lock); çıkılıyor."; exit 1; }
export repo=$(cd "$(dirname "$0")/.." && pwd)
RAW=/data/raw/cse-cic-ids2018
X=/data/interim/pcap2018
export ZOUT=/data/interim/zeek/cse-cic-ids2018 NOUT=/data/interim/nfstream/cse-cic-ids2018
JOBS=${JOBS:-3}
export ZEEK_MEM=${ZEEK_MEM:-4g} NF_MEM=${NF_MEM:-6g}
DAYS=("$@")
[ ${#DAYS[@]} -gt 0 ] || DAYS=(Wednesday-28-02-2018 Thursday-01-03-2018 Friday-02-03-2018)

zeek_one() {  # $1 = gün, $2 = pcap
  local n o; n=$(basename "$2"); o="$ZOUT/$1/$n"
  [ -f "$o/parquet/_zeek_summary.json" ] && return 0
  if "$repo/scripts/run_zeek.sh" "$2" "$o/logs" > /dev/null \
     && (cd "$repo" && uv run --frozen python -I scripts/zeek_logs_to_parquet.py "$o/logs" "$o/parquet.tmp" > "$o/convert.txt"); then
    rm -rf -- "$o/parquet" && mv -- "$o/parquet.tmp" "$o/parquet" && rm -f -- "$o"/logs/*.log
    echo "OK   zeek $1/$n"
  else
    echo "HATA zeek $1/$n"
  fi
}
nf_one() {
  local n f; n=$(basename "$2"); f="$NOUT/$1/$n.parquet"
  [ -f "$f" ] && return 0
  if "$repo/scripts/run_nfstream.sh" "$2" "$f" > "$NOUT/$1/$n.json" 2> "$NOUT/$1/$n.stderr"; then
    echo "OK   nfstream $1/$n $(cut -c1-90 "$NOUT/$1/$n.json")"
  else
    echo "HATA nfstream $1/$n"
  fi
}
export -f zeek_one nf_one

rc=0
for d in "${DAYS[@]}"; do
  echo "=== $d  $(date -u +%FT%TZ)"
  if [ ! -f "$X/$d/.unzipped" ]; then
    need=$(unzip -l "$RAW/$d/pcap.zip" | tail -n 1 | awk '{print $1}')
    read -r total used <<< "$(df -B1 --output=size,used /data | tail -n 1)"
    if [ $(( (used + need) * 100 / total )) -ge 85 ]; then
      echo "HATA disk: açılırsa /data %85'i aşar (need=$need), $d atlandı"; rc=1; continue
    fi
    echo "açılıyor: $d ($(numfmt --to=iec "$need") B; çıktı vermeden 20-40 dk sürebilir)  $(date -u +%T)"
    mkdir -p "$X/$d" && unzip -q -o "$RAW/$d/pcap.zip" -d "$X/$d" && touch "$X/$d/.unzipped" \
      || { echo "HATA unzip $d"; rc=1; continue; }
    echo "açıldı: $(find "$X/$d" -type f ! -name .unzipped | wc -l) dosya, $(du -sh "$X/$d" | cut -f1)  $(date -u +%T)"
  fi
  mkdir -p "$ZOUT/$d" "$NOUT/$d"
  list=$(mktemp)
  find "$X/$d" -type f -size +0 ! -name .unzipped ! -name '*.lnk' ! -name '*.log' ! -name '*.jsonl' | sort > "$list"
  echo "iş: $(wc -l < "$list") dosya (boş dosyalar hariç)"
  xargs -a "$list" -P "$JOBS" -I{} bash -c 'zeek_one "$0" "$1"' "$d" {} &
  zp=$!
  xargs -a "$list" -P "$JOBS" -I{} bash -c 'nf_one "$0" "$1"' "$d" {} &
  np=$!
  wait "$zp"; wait "$np"
  rm -f "$list"
  echo "--- $d bitti $(date -u +%FT%TZ): zeek OK=$(find "$ZOUT/$d" -name _zeek_summary.json | wc -l), nfstream OK=$(find "$NOUT/$d" -name '*.parquet' | wc -l)"
done
echo "=== Bitti $(date -u +%FT%TZ) rc=$rc"
df -h /data | tail -n 1
exit "$rc"
