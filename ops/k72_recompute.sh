#!/usr/bin/env bash
# K72/K73 + K72b yeniden hesaplama (21 Ara 2026). Yeniden eğitim YOK, CTU-13 hariç.
#  K72 : akışta doğrulama süresi eğitim günü başına bir fazla blok sayıyordu (blok ızgarası öncesi kırıntı).
#  K73 : kırıntı kayıtları kalibrasyon kümesinden de çıkarılır (süre ve kayıtlar aynı destekten; validation_support).
#  K72b: beacon dış hedef = genel IPv4 VE iç önek dışı (CTU-13'te 147.32/16) -> CTU-13 koşuları yeniden eğitilir.
#  K55 dönemi çıktıları /data/results_k55'e taşınır (silinmez); bütün değerlendirme/istatistik/şekil çıktıları yeniden üretilir.
# tmux içinde:  set -o pipefail; bash ops/k72_recompute.sh 2>&1 | tee /data/k72_recompute.log; echo "exit=$?"
set -uo pipefail
cd /data/projects/yl-tez || exit 1
PY=".venv/bin/python -u -I"
R=/data/results; K=/data/results_k55; L=/data/k72_logs
mkdir -p "$L"
FAILED=()
step() {        # bağımsız adım: hata listelenir, devam edilir
  local name=$1; shift
  echo "=== $(date '+%F %T') $name"
  if "$@" > "$L/$name.log" 2>&1; then echo "OK   $name"; else echo "HATA $name (bkz. $L/$name.log)"; FAILED+=("$name"); fi
}
must() {        # kritik adım: hata olursa bağımlı adımlar çalıştırılmaz, betik durur
  step "$@"
  if [[ " ${FAILED[*]} " == *" $1 "* ]]; then echo "DUR: kritik adım başarısız ($1); bağımlı adımlar çalıştırılmadı"; exit 1; fi
}
if systemctl is-active --quiet yl-main 2>/dev/null; then echo "HATA: yl-main servisi çalışıyor; önce durdurun."; exit 1; fi

# 0) arşiv (K78): tamamlanma işareti ve manifest; yarım arşiv varsa dur
if [[ -f $K/ARCHIVE_COMPLETE ]]; then
  echo "arşiv tamam ($K); 0. adım atlandı"
elif [[ -e $K ]]; then
  echo "DUR: $K var ama ARCHIVE_COMPLETE yok (yarım arşiv?). İçeriği kontrol edin; tamamsa: touch $K/ARCHIVE_COMPLETE"; exit 1
else
  T=$K.inprogress; mkdir -p "$T/post_done_main" "$T/post_done_k65q" "$T/runs_ctu13" || exit 1
  for d in "$R"/*; do n=$(basename "$d"); case $n in runs|main|k65q) continue;; esac; mv "$d" "$T/" || exit 1; done
  for m in "$R"/main/post_done/post_*; do [[ -e $m ]] && { mv "$m" "$T/post_done_main/" || exit 1; }; done
  for m in "$R"/k65q/post_done/{b11_*,k65_compare_r2,k65_figs,k65_post_*,k65_r2,k65_r2_incl}; do [[ -e $m ]] && { mv "$m" "$T/post_done_k65q/" || exit 1; }; done
  for r in "$R"/runs/ctu13_s09_*; do [[ -e $r ]] && { mv "$r" "$T/runs_ctu13/" || exit 1; }; done
  (cd "$T" && find . -type f | sort > MANIFEST.txt) && mv "$T" "$K" && date '+%F %T' > "$K/ARCHIVE_COMPLETE" || exit 1
  echo "arşiv: $K"
fi

# 1) K73 eşikleri (kritik): bütün akış koşuları + ana koşularda ağ büyüklüğü bütçesi; sonra bütünlük kontrolü
must k73_recal_flow     $PY scripts/recalibrate.py '*_flow_*'
must k73_recal_h100     $PY scripts/recalibrate.py '*_main' --per100 5
must threshold_check    $PY scripts/check_thresholds.py
# 2) ana kuyruğun değerlendirme işleri (kritik: eval3/stats3/explore3 ve duyarlılıklar)
must run_main_post      $PY scripts/run_main.py
# 2b) plan §10 duyarlılıkları ve K63 sağlamlık analizleri (makaledeki sağlamlık tablosu); daha önce elle çalıştırılmıştı
EV="$PY scripts/evaluate_runs.py"; ST="$PY scripts/stats_main.py"
step eval_s38           $EV '*_main' --arms nofix,noign --out eval3_s38 --summary summary_all.csv --n-chance 0
step eval_nosnap        $EV '*_flow_*_main' --arms nosnap --out eval3_nosnap --summary summary_all.csv --n-chance 0
step eval_d300          $EV '*_main' --arms main --delta 300 --out eval3_d300 --summary summary_all.csv --n-chance 0
step eval_d1800         $EV '*_main' --arms main --delta 1800 --out eval3_d1800 --summary summary_all.csv --n-chance 0
step eval_nodelay       $EV '*_flow_*_main' --arms main --nodelay --out eval3_nodelay --summary summary_all.csv --n-chance 0
for arm in noinf att_benign att_attack; do step stats_$arm $ST --eval-dir eval3 --arm $arm --out stats3 --suffix _$arm; done
for arm in nofix noign; do step stats_$arm $ST --eval-dir eval3_s38 --arm $arm --out stats3 --suffix _$arm; done
step stats_nosnap       $ST --eval-dir eval3_nosnap --arm nosnap --out stats3 --suffix _nosnap --allow-incomplete
step stats_d300         $ST --eval-dir eval3_d300 --out stats3 --suffix _d300
step stats_d1800        $ST --eval-dir eval3_d1800 --out stats3 --suffix _d1800
step stats_nodelay      $ST --eval-dir eval3_nodelay --out stats3 --suffix _nodelay --allow-incomplete
step stats_b1           $ST --eval-dir eval3 --budget 1 --out stats3 --suffix _b1
step stats_b20          $ST --eval-dir eval3 --budget 20 --out stats3 --suffix _b20
step stats_wide         $ST --eval-dir eval3 --variant wide --out stats3 --suffix _wide
step stats_oper         $ST --eval-dir eval3 --variant oper --out stats3 --suffix _oper
step stats_clu          $ST --eval-dir eval3 --cluster campaign --out stats3 --suffix _clu
step stats_h100         $ST --eval-dir eval2_h100 --out stats3 --suffix _h100
# 3) CTU-13 (K72b): yeniden eğitim + değerlendirme + tanı
step ctu13_train        bash scripts/run_ctu13.sh s09 train
step ctu13_eval         bash scripts/run_ctu13.sh s09 eval
step ctu13_diag         $PY scripts/ctu13_diag.py s09
# 4) K65 Faz 1 (eval3/explore3 ve *_ep200'e bağlı), sonra K65 kuyruğu (R2, şekil 1-4) ve B11
step k65_faz1           bash ops/k65_faz1.sh
step run_k65            $PY scripts/run_k65.py
step run_k65_b11        $PY scripts/run_k65.py --stages k65_hrel,k65_hrel_post,k65_hrel_cmp
step k65_compare        $PY scripts/k65_compare.py   # K90: Deep SVDD / kural / inceltme / nx tabloları (results/k65)
# 5) diğer keşifsel analizler ve tanılar
step rolling_recal      $PY scripts/rolling_recal.py '*_main'
step neg_control        $PY scripts/neg_control.py '*_main' --thr-file recal.json
step episode_manifest   $PY scripts/episode_manifest.py
step cost_table         $PY scripts/cost_table.py
step check_oracle       $PY scripts/check_oracle.py 'cic*_main' --explore-dir explore3 --thr-file recal.json
step common_support     $PY scripts/check_common_support.py
# 6) makaledeki bütün veri şekilleri (K79): 1-4, 5 (kayan kalibrasyon), 6 (maliyet), 7 (AMOC); iki dil
for lg in en tr; do
  step figs14_$lg       $PY scripts/make_figures.py --lang $lg
  step fig5_$lg         $PY scripts/fig5_rolling.py --lang $lg
  step fig6_$lg         $PY scripts/k65_figures.py --in-dir $R/stats3 --out-dir $R/figures --lang $lg
  step fig7_$lg         $PY scripts/k65_fig_amoc.py --csv $R/k65/r2_amoc.csv --out-dir $R/figures --lang $lg
done
echo "=== $(date '+%F %T') BİTTİ"
if ((${#FAILED[@]})); then echo "HATA: ${#FAILED[@]} adım başarısız: ${FAILED[*]}"; exit 1; fi
echo "Bütün adımlar başarılı"
