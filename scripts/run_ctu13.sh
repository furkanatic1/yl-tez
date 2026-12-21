#!/usr/bin/env bash
# K69 CTU-13 dış doğrulama pilotu (keşifsel): Zeek görünümü, pencere bağlamı (W = 300), uçtan uca.
# Kullanım (repo kökünde): [MIN_OUT=1] bash scripts/run_ctu13.sh <gün> [labels|feat|train|eval|all]
#   labels: Zeek TSV -> Parquet, etiket/epizod (+ binetflow kıyası), tutarlılık raporu
#   feat  : akış + pencere (MIN_OUT: en az bu kadar akış başlatan iç host; 0 = hepsi) + beacon öznitelikleri, bölmeler
#   train : IF / ECOD / AE / Deep SVDD (tohum 11, 23, 37), max-|z|, kalıcı-nadir kural (rule_beacon)
#   eval  : evaluate_runs (eval_ctu13), explore_runs (explore_ctu13), ctu13_report
# Biten koşular atlanır (scores_test.parquet varsa). Ham veri <kök>/raw/ctu13/<gün>/ salt okunur girdidir; oradan kod çalıştırılmaz.
set -euo pipefail
DAY=${1:?gün (ör. s09)}
STAGE=${2:-all}
ROOT=${YL_DATA:-/data}
PY=${PY:-".venv/bin/python -u -I"}
DETS=${DETS:-"if ecod ae dsvdd"}
SEEDS=${SEEDS:-"11 23 37"}
RAW=$ROOT/raw/ctu13/$DAY
ts() { date '+%F %T'; }
FAIL=0   # K76: alt adım hataları gizlenmez; betik sonunda sıfır dışı kodla çıkar

if [[ $STAGE == labels || $STAGE == all ]]; then
  echo "[$(ts)] labels: $DAY"
  $PY scripts/zeek_logs_to_parquet.py "$RAW/bro" "$ROOT/interim/zeek/ctu-13/$DAY/parquet" --logs conn,dns,ssl
  BF=$(ls "$RAW"/*.binetflow 2>/dev/null | head -1 || true)
  $PY scripts/ctu13_prepare.py "$DAY" ${BF:+--binetflow "$BF"}
fi

if [[ $STAGE == feat || $STAGE == all ]]; then
  echo "[$(ts)] feat: $DAY (MIN_OUT=${MIN_OUT:-0})"
  $PY scripts/flow_features.py ctu13 zeek "$DAY"
  $PY scripts/window_features.py ctu13 zeek "$DAY" --W 300 --min-out "${MIN_OUT:-0}"
  $PY scripts/beacon_features.py ctu13 zeek "$DAY"
  $PY scripts/ctu13_splits.py "$DAY" --sensors zeek
fi

run() {  # run <dedektör> <tohum>
  local rid="ctu13_${DAY}_zeek_W300_$1_s$2"
  if [[ -f $ROOT/results/runs/$rid/scores_test.parquet ]]; then echo "[$(ts)] ATLA $rid"; return 0; fi
  echo "[$(ts)] KOŞU $rid"
  $PY scripts/train_detect.py ctu13 "$DAY" zeek window "$1" --seed "$2" --mode full || { echo "[$(ts)] HATA $rid"; FAIL=1; }
}
if [[ $STAGE == train || $STAGE == all ]]; then
  for det in $DETS; do for s in $SEEDS; do run "$det" "$s"; done; done
  run maxz 11
  run rule_beacon 11
fi

if [[ $STAGE == eval || $STAGE == all ]]; then
  echo "[$(ts)] eval"
  $PY scripts/evaluate_runs.py "ctu13_${DAY}_*" --arms main --out eval_ctu13 --summary "summary_ctu13_${DAY}.csv" || FAIL=1
  $PY scripts/explore_runs.py "ctu13_${DAY}_*" --out explore_ctu13 --summary "explore_ctu13_${DAY}.csv" || FAIL=1
  $PY scripts/ctu13_report.py "$DAY"
fi
echo "[$(ts)] BİTTİ ($STAGE)"
if ((FAIL)); then echo "[$(ts)] HATA: en az bir alt adım başarısız"; exit 1; fi
