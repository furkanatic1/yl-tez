#!/usr/bin/env bash
# Pilot (ANALYSIS_PLAN §11.1): ana matrisin bütün yapılandırmaları + maxz referansı, tek tohum (11), SADECE train/val.
# Bellek: 2018 akış koşuları tepe RSS ~40 GB -> SIRAYLA (-P 1); diğerleri 2 paralel (her biri 4 iş parçacığı).
# Başarı ölçütü çıkış kodu + report.json varlığı (alt kabukta pipefail yoktu; OOM ile öldürülen koşu "OK" görünüyordu).
# Tamamlanmış koşular atlanır (report.json varsa).
# Kullanım: scripts/pilot_all.sh  -> log: /data/results/pilot_<tarih>.log
set -uo pipefail
cd "$(dirname "$0")/.."
light=(); heavy=()
for spec in "cic2017 f17" "cic2018 fold1" "cic2018 fold2"; do
  for s in zeek nfstream; do
    for d in if ecod ae maxz; do
      if [ "${spec%% *}" = cic2018 ]; then heavy+=("$spec $s flow $d"); else light+=("$spec $s flow $d"); fi
    done
    for d in if ecod ae lstm maxz; do light+=("$spec $s window $d"); done
  done
done
run() {
  set -o pipefail
  set -- $1
  ctx=$([ "$4" = flow ] && echo flow || echo W300$([ "$5" = lstm ] && echo L30))
  id="$1_$2_$3_${ctx}_$5_s11"
  rp="/data/results/runs/$id/report.json"
  [ -f "$rp" ] && { echo "ATLA $id"; return 0; }
  out=$(uv run --frozen python -I scripts/train_detect.py "$@" 2>&1 | tail -n 3); rc=$?
  if [ $rc -eq 0 ] && [ -f "$rp" ]; then echo "OK   $(printf '%s\n' "$out" | tail -n 1)"; else echo "HATA $id (rc=$rc) :: $(printf '%s' "$out" | tr '\n' ' ')"; fi
}
export -f run
printf '%s\n' "${light[@]}" | xargs -P 2 -I{} bash -c 'run "$1"' _ {}
printf '%s\n' "${heavy[@]}" | xargs -P 1 -I{} bash -c 'run "$1"' _ {}
