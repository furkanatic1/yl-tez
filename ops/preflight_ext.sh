#!/usr/bin/env bash
# 15 Kas uzun kuyruk (B: LODO, günler arası kalibrasyon; XAI; C: hedef port, güvenlik payı, LSTM L) için ÖN KONTROL.
# Gerçek veride her yeni kod yolundan birer kısa koşu (etiket "pf"), sonuç kontrolü, temizlik; hepsi geçerse kuyruğu başlatır.
# Ayrıca (A1) Perşembe teşhisi çıktısı log'a yazılır. Kullanım (tmux içinde):
#   bash ops/preflight_ext.sh 2>&1 | tee /data/results/preflight.log
set -uo pipefail
cd /data/projects/yl-tez
PY=.venv/bin/python
fail() { echo; echo "### ÖN KONTROL BAŞARISIZ: $* — kuyruk BAŞLATILMADI."; exit 1; }
step() { echo; echo "### $(date -u +%H:%M:%S) $*"; }

step "1/8 durum"
[ "$(systemctl is-active yl-main)" != "active" ] || fail "yl-main zaten çalışıyor"
git diff --quiet && git diff --cached --quiet || fail "commit edilmemiş değişiklik var (önce commit)"
uv run --frozen pytest -q || fail "birim testleri"
avail=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); echo "boş disk: ${avail} GB"
[ "$avail" -ge 60 ] || fail "/data'da en az 60 GB boş alan gerekli (yeni koşular ~25–35 GB)"

step "2/8 yeni bölmeler (lodo, xcal)"
$PY -u -I scripts/make_splits.py cic2018 --folds lodo,xcal | tail -4 || fail "make_splits"

run() { local name=$1; shift; step "koşu: $name"; $PY -u -I scripts/train_detect.py "$@" --mode full --tag pf 2>&1 | grep -E "xai:|run_id|Error|error|HATA" | tail -3
        [ "${PIPESTATUS[0]}" -eq 0 ] || fail "$name"; }
step "3/8 kısa gerçek koşular"
run "AE + XAI (2017 pencere)"        cic2017 f17 zeek window ae --xai
run "LSTM L=10 + XAI (2017 pencere)" cic2017 f17 zeek window lstm --L 10 --xai
run "IF + XAI (2017 akış)"           cic2017 f17 zeek flow if --xai
run "IF günler arası kalibrasyon"    cic2018 xcal zeek window if
run "ECOD LODO (2018 pencere)"       cic2018 lodo nfstream window ecod

step "4/8 çıktı kontrolü"
$PY -I - <<'PYC' || fail "çıktı kontrolü"
import json, pathlib, numpy as np, pandas as pd, sys
R = pathlib.Path("/data/results/runs"); bad = []
def rep(r): return json.loads((R / r / "report.json").read_text())
for r in ["cic2017_f17_zeek_W300_ae_s11_pf", "cic2017_f17_zeek_W300L10_lstm_s11_pf", "cic2017_f17_zeek_flow_if_s11_pf",
          "cic2018_xcal_zeek_W300_if_s11_pf", "cic2018_lodo_nfstream_W300_ecod_s11_pf"]:
    if "test_n" not in rep(r): bad.append(r + ": test_n yok")
for r in ["cic2017_f17_zeek_W300_ae_s11_pf", "cic2017_f17_zeek_W300L10_lstm_s11_pf", "cic2017_f17_zeek_flow_if_s11_pf"]:
    x = pd.read_parquet(R / r / "xai.parquet"); A = x[[c for c in x.columns if c.startswith("x__")]].to_numpy()
    print(r, "xai", x.shape, "sonlu:", bool(np.isfinite(A).all()), "en sık ilk öznitelik:", pd.Series(x.columns[[c.startswith("x__") for c in x.columns]][A.argmax(1)]).value_counts().index[0])
    if not len(x) or not np.isfinite(A).all(): bad.append(r + ": xai")
c = json.loads((R / "cic2018_xcal_zeek_W300_if_s11_pf/cal.json").read_text())
print("xcal: Thu", round(c["hours"], 1), "sa; eşik B5 val/cal:", round(c["thresholds_val"]["5.0"], 4), round(c["thresholds"]["5.0"], 4))
if not (0 < c["hours"] < 30): bad.append("xcal saat")
print("SORUN:", bad) if bad else print("çıktılar tamam")
sys.exit(1 if bad else 0)
PYC
step "koşu: IF + hedef port (2017 akış)"
$PY -I scripts/train_detect.py cic2017 f17 zeek flow if --dport --mode full --tag pfd >/dev/null 2>&1 || fail "dport koşusu"
$PY -I -c "
import json; a=json.load(open('/data/results/runs/cic2017_f17_zeek_flow_if_s11_pfd/report.json'))['d_features']; b=json.load(open('/data/results/runs/cic2017_f17_zeek_flow_if_s11_main/report.json'))['d_features']
print('dport d', a, '> ana d', b); assert a > b" || fail "hedef port özniteliği eklenmedi"

step "5/8 değerlendirme + XAI özeti kısa testi"
$PY -u -I scripts/evaluate_runs.py '*_pf' --arms main --out eval_pf --summary s.csv --n-chance 5 | tail -1 | grep -q "BİTTİ: 5/5" || fail "evaluate_runs (pf)"
$PY -u -I scripts/evaluate_runs.py 'cic2018_xcal_*_pf' --arms main --out eval_pf_cal --summary s.csv --n-chance 0 --thr-file cal.json | tail -1 | grep -q "BİTTİ: 1/1" || fail "evaluate_runs --thr-file cal.json"
echo "değerlendirme tamam"

step "6/8 temizlik"
rm -rf /data/results/runs/*_pf /data/results/runs/*_pfd /data/results/eval_pf /data/results/eval_pf_cal
echo "pf koşuları silindi"

step "7/8 (A1) Perşembe teşhisi"
$PY -u -I scripts/diag_thursday.py || echo "(teşhis betiği hata verdi; kuyruğu etkilemez)"

step "8/8 kuyruk"
$PY -I scripts/run_main.py --dry-run | head -1
touch /data/results/main/ENABLED
sudo systemctl start yl-main && sleep 30 && tail -3 /data/results/main/run_main.log
echo; echo "### ÖN KONTROL TAMAM — kuyruk çalışıyor (systemd; elektrik kesintisinde kaldığı yerden devam eder)."
