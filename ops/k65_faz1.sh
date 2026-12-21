#!/usr/bin/env bash
# K65 Faz 1 — mevcut sonuçlardan ek analizler (KEŞİFSEL; sapma kaydı 2026-12-12). Yeni model eğitimi yok.
# Ön koşul: run_main.py varsayılan aşamaları (main, sens_epochs [*_ep200], abl_L) ve post_eval3 (eval3, explore3).
# tmux içinde çalıştır:  bash ops/k65_faz1.sh 2>&1 | tee /data/results/k65/faz1_run.log
# Her adımın çıktısı /data/results/k65/logs/<adım>.log; bir adımın hatası diğerlerini durdurmaz.
set -uo pipefail
cd /data/projects/yl-tez || exit 1
PY=".venv/bin/python -u -I"
L=/data/results/k65/logs
mkdir -p "$L"
FAILED=()
step() {
  local name=$1; shift
  echo "=== $(date '+%F %T') $name"
  if "$@" > "$L/$name.log" 2>&1; then echo "OK   $name"; else echo "HATA $name (bkz. $L/$name.log)"; FAILED+=("$name"); fi
}
# A1: kâhin eşikte (testte FA = 5/sa) birincil testlerin eşleştirilmiş sürümü (explore3 ttdx_ tabloları)
step A1_oracle          $PY scripts/stats_main.py --eval-dir eval3 --ttd-dir explore3 --ttd-prefix ttdx_ --variant oracle --out stats3 --suffix _oracle
# A10: ×4 eğitim bütçesi koşularının eval3 kurallarıyla değerlendirilmesi ve karşılaştırma (ayrı özet dosyası!)
step A10_recal_ep200    $PY scripts/recalibrate.py '*_ep200' --skip-done
step A10_eval_ep200     $PY scripts/evaluate_runs.py '*_ep200' --arms main --out eval3 --summary summary_ep200.csv --thr-file recal.json --n-chance 0
step A10_stats_x4       $PY scripts/stats_main.py --eval-dir eval3 --out stats3_x4
# A4–A6: eşleştirilmiş etki büyüklüğü, işaret çevirme p, τ duyarlılığı, tohum değişkenliği (ana ve kâhin)
step A4_A6_first        $PY scripts/k65_stats_extra.py --eval-dir eval3 --out k65
step A4_A6_oracle       $PY scripts/k65_stats_extra.py --eval-dir eval3 --ttd-dir explore3 --ttd-prefix ttdx_ --variant oracle --out k65 --suffix _oracle
# A7: LSTM sekans uzunluğunun doğrulama kaybıyla etiketsiz seçimi
step A7_lstm_L          $PY scripts/k65_lstm_valloss.py --out k65
# A9: telemetri hacmi ve offline sensör hızı
step A9_telemetry       $PY scripts/k65_telemetry.py --out k65
# A3: alarm sınıf kırılımı (en uzun adım; 174 koşu)
step A3_alarm_breakdown $PY scripts/k65_alarm_breakdown.py '*_main' --out k65
echo "=== $(date '+%F %T') BİTTİ"
if ((${#FAILED[@]})); then echo "HATA: ${#FAILED[@]} adım başarısız: ${FAILED[*]}"; exit 1; fi
echo "Bütün adımlar başarılı"
