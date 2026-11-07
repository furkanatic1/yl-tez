#!/usr/bin/env bash
# Pilot (ANALYSIS_PLAN §11.1): ana matrisin bütün yapılandırmaları + maxz referansı, tek tohum (11), SADECE train/val.
# 2 paralel iş (her biri 4 iş parçacığı). Tamamlanmış koşular atlanır (report.json varsa).
# Kullanım: scripts/pilot_all.sh  -> log: /data/results/pilot_<tarih>.log
set -uo pipefail
cd "$(dirname "$0")/.."
jobs=()
for spec in "cic2017 f17" "cic2018 fold1" "cic2018 fold2"; do
  for s in zeek nfstream; do
    for d in if ecod ae maxz; do jobs+=("$spec $s flow $d"); done
    for d in if ecod ae lstm maxz; do jobs+=("$spec $s window $d"); done
  done
done
run() {
  set -- $1
  ctx=$([ "$4" = flow ] && echo flow || echo W300$([ "$5" = lstm ] && echo L30))
  id="$1_$2_$3_${ctx}_$5_s11"
  [ -f "/data/results/runs/$id/report.json" ] && { echo "ATLA $id"; return 0; }
  if out=$(uv run --frozen python -I scripts/train_detect.py "$@" 2>&1 | tail -n 1); then echo "OK   $out"; else echo "HATA $id :: $out"; fi
}
export -f run
printf '%s\n' "${jobs[@]}" | xargs -P 2 -I{} bash -c 'run "$1"' _ {}
