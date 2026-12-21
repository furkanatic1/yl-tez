#!/usr/bin/env python3
"""F6 ana deney yürütücüsü (ANALYSIS_PLAN §13): kaldığı yerden devam eden, bellek farkında iş kuyruğu.

- İş listesi: aşamalar (varsayılan "main,sens_epochs"); her iş = bir train_detect.py --mode full çağrısı.
- Eşzamanlılık: en fazla --workers (2) iş; 2018 akış işleri "ağır" (tepe RSS ~40–60 GB) -> aynı anda en fazla 1 ağır iş.
- Sıralama: aşamalar sırayla; aşama içinde tahmini süresi en uzun iş önce (LPT), ağır kısıtına uyarak.
- Devam etme: report.json'da test_n var VE scores_test.parquet satır sayısı tutuyorsa iş atlanır (elektrik kesintisi /
  yeniden başlatma sonrası yarım kalan işler baştan koşulur).
- Günlük: /data/results/main/run_main.log (START/OK/HATA, çıkış kodu, süre); her işin tam çıktısı logs/<run_id>.log.
- systemd ile açılışta başlar (ops/systemd/yl-main.service, --require-enabled): /data/results/main/ENABLED yoksa çıkar.
  Kuyruk HATA'sız biterse ENABLED silinir (bir sonraki açılışta yeniden başlamaz).
Kullanım: .venv/bin/python -I scripts/run_main.py [--dry-run] [--stages main,sens_epochs] [--workers 2]
"""
import argparse
import fcntl
import json
import os
import pathlib
import signal
import subprocess
import sys
import threading
import time

REPO = pathlib.Path(__file__).resolve().parents[1]
ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
OUT = ROOT / "results/main"
PY = str(REPO / ".venv/bin/python")
SEEDS = (11, 23, 37, 41, 53)
SPECS = (("cic2017", "f17"), ("cic2018", "fold1"), ("cic2018", "fold2"))
SENSORS = ("zeek", "nfstream")


def est_min(ds, fold, ctx, det, mult=1.0):
    """Pilot sürelerinden kaba tahmin (dk) — sadece sıralama ve süre tahmini için."""
    if ds == "cic2017":
        m = {"lstm": 8, "ae": 12 if ctx == "flow" else 2}.get(det, 2)
    else:
        big = fold.split("_g")[0] in ("fold2", "lodo")
        if det == "lstm":
            m = 120 if big else 60
        elif det == "ae":
            m = (50 if big else 30) if ctx == "flow" else (8 if big else 5)
        else:
            m = 10 if ctx == "flow" else 3
    return m * mult


def abl_jobs(stage):
    """Ablasyonlar (plan §3; tohumlar ana matrisle aynı, ECOD tek koşu). Eşikler düzeltilmiş val_hours'la (K55) üretilir."""
    J = []
    for ds, fold in SPECS:
        for s in SENSORS:
            if stage == "abl_beacon":      # pencere W=300, IF + Dense AE; beacon yok / naif
                specs = [(det, b, 300) for det in ("if", "ae") for b in ("none", "naive")]
            elif stage == "abl_W":         # W ∈ {60, 900}; IF, ECOD, Dense AE
                specs = [(det, "ext", W) for det in ("if", "ecod", "ae") for W in (60, 900)]
            else:
                raise SystemExit(f"bilinmeyen aşama: {stage}")
            for det, beacon, W in specs:
                for seed in (SEEDS if det in ("if", "ae") else (11,)):
                    rid = f"{ds}_{fold}_{s}_W{W}_{det}_s{seed}" + (f"_b{beacon}" if beacon != "ext" else "") + "_abl"
                    args = [ds, fold, s, "window", det, "--W", str(W), "--beacon", beacon, "--seed", str(seed),
                            "--mode", "full", "--tag", "abl"]
                    J.append(dict(id=rid, args=args, heavy=False, stage=stage, after=set(),
                                  est=est_min(ds, fold, "window", det) * (2.0 if W == 60 else 1.0)))
    return J


def tjob(ds, fold, s, ctx, det, seed, tag, stage, extra=(), W=300, L=30, beacon="ext", mult=1.0, after=()):
    """Bir train_detect.py --mode full işi; run_id train_detect'teki tanımla aynı."""
    c = "flow" if ctx == "flow" else f"W{W}" + (f"L{L}" if det in ("lstm", "aeseq") else "")
    rid = f"{ds}_{fold}_{s}_{c}_{det}_s{seed}" + (f"_b{beacon}" if ctx == "window" and beacon != "ext" else "") + f"_{tag}"
    args = [ds, fold, s, ctx, det, "--W", str(W), "--L", str(L), "--beacon", beacon, "--seed", str(seed), "--mode", "full",
            "--tag", tag] + list(extra)
    return dict(id=rid, args=args, heavy=(ds == "cic2018" and ctx == "flow"), stage=stage,
                est=est_min(ds, fold, ctx, det, mult), after=set(after))


def cjob(jid, cmds, stage, after=(), est=30, heavy=True):
    """Komut işi (bölme üretimi / değerlendirme / özet); tamamlanma işareti results/main/post_done/<id>."""
    script = " && ".join(cmds)
    return dict(id=jid, cmd=["bash", "-c", "set -o pipefail; " + script], heavy=heavy, stage=stage, est=est, after=set(after))


def py(script, *args):
    return " ".join([PY, "-u", "-I", f"scripts/{script}"] + [f"'{x}'" if "*" in x else x for x in args])


def ext_jobs(stage):
    """15 Kas sonrası kuyruk (B, C, XAI; sohbet kararı): her biri plan §3/§10/§11.7'deki bir maddeye karşılık gelir."""
    J = []
    seeds_of = lambda det: SEEDS if det in ("if", "ae", "lstm") else (11,)  # noqa: E731
    if stage == "prep":
        J.append(cjob("prep_splits", [py("make_splits.py", "--legacy-grid", "cic2018", "--folds", "lodo,xcal"),
                                      py("make_splits.py", "--legacy-grid", "cic2018", "--folds", "fold1,fold2", "--guard", "0", "--suffix", "_g0"),
                                      py("make_splits.py", "--legacy-grid", "cic2018", "--folds", "fold1,fold2", "--guard", "1800", "--suffix", "_g30"),
                                      py("make_splits.py", "--legacy-grid", "cic2018", "--folds", "fold1,fold2", "--guard", "7200", "--suffix", "_g120")],
                      "prep", est=40))
    elif stage in ("lodo", "xcal"):        # plan §10.9 LODO; §11.7 A4 günler arası kalibrasyon
        for s in SENSORS:
            for ctx, dets in (("flow", ("if", "ecod", "ae", "maxz")),
                              ("window", ("if", "ecod", "ae", "maxz") + (("lstm",) if stage == "xcal" else ()))):
                for det in dets:
                    for seed in seeds_of(det):
                        J.append(tjob("cic2018", stage, s, ctx, det, seed, stage, stage, after=("prep",),
                                      mult=1.6 if stage == "xcal" else 1.0))
    elif stage == "xai":                   # AS5 (K57): 3 tohum (kararlılık), ECOD/maxz tek
        for ds, fold in SPECS:
            for s in SENSORS:
                for ctx, dets in (("flow", ("if", "ecod", "ae", "maxz")), ("window", ("if", "ecod", "ae", "lstm", "maxz"))):
                    for det in dets:
                        for seed in ((11, 23, 37) if det in ("if", "ae", "lstm") else (11,)):
                            J.append(tjob(ds, fold, s, ctx, det, seed, "xai", stage, extra=("--xai",), mult=1.1))
    elif stage == "xai_faith":             # K61: açıklama sadakati (silme testi), tohum 11, bütün yapılandırmalar
        for ds, fold in SPECS:
            for s in SENSORS:
                for ctx, dets in (("flow", ("if", "ecod", "ae", "maxz")), ("window", ("if", "ecod", "ae", "lstm", "maxz"))):
                    for det in dets:
                        J.append(tjob(ds, fold, s, ctx, det, 11, "xaif", stage, extra=("--xai",), mult=1.15))
    elif stage == "abl_dport":             # plan §3: hedef port kategorik öznitelik (akış, IF + Dense AE)
        for ds, fold in SPECS:
            for s in SENSORS:
                for det in ("if", "ae"):
                    for seed in SEEDS:
                        J.append(tjob(ds, fold, s, "flow", det, seed, "dport", stage, extra=("--dport",)))
    elif stage == "sens_guard":            # plan §10.6: 2018 güvenlik payı 0 / 30 / 120 dk (tohum 11)
        for g in ("_g0", "_g30", "_g120"):
            for fold in ("fold1", "fold2"):
                for s in SENSORS:
                    for ctx in ("flow", "window"):
                        for det in ("if", "ecod", "ae"):
                            J.append(tjob("cic2018", fold + g, s, ctx, det, 11, "guard", stage, after=("prep",)))
    elif stage == "abl_L":                 # plan §3: LSTM sekans uzunluğu 10 / 50
        for ds, fold in SPECS:
            for s in SENSORS:
                for L in (10, 50):
                    for seed in SEEDS:
                        J.append(tjob(ds, fold, s, "window", "lstm", seed, "abl", stage, L=L, mult={10: 0.5, 50: 1.8}[L]))
    elif stage == "post":                  # değerlendirmeler (kendi aşamaları bitince; şans kontrolü yalnız LODO'da)
        ev = lambda pat, out, *x: py("evaluate_runs.py", pat, "--arms", "main", "--out", out, "--summary", "summary_all.csv",  # noqa: E731
                                     "--skip-done", *x)
        ev4 = lambda pat, out, *x: py("evaluate_runs.py", pat, "--out", out, "--summary", "summary_all.csv",  # noqa: E731
                                      "--skip-done", *x)  # dört etiket kolu
        J += [cjob("post_h100", [py("recalibrate.py", "*_main", "--per100", "5", "--skip-done"),
                                 ev("*_main", "eval2_h100", "--thr-file", "recal_h100.json", "--n-chance", "0"),
                                 py("stats_main.py", "--eval-dir", "eval2_h100", "--out", "stats2_h100")], "post", after=("main",), est=90),
              cjob("post_verify", [py("verify_evaluator.py", "--pattern", "*_s11_main")], "post", after=("main",), est=60,
                   heavy=False),
              # K59: ana değerlendirmenin düzeltilmiş test süresiyle yenilenmesi (eval3, stats3, explore3; AS3, hafıza payı)
              cjob("post_eval3", [py("recalibrate.py", "*_main", "--skip-done"),             # K55 eşikleri (recal.json)
                                  ev4("*_main", "eval3", "--thr-file", "recal.json", "--n-chance", "200"),
                                  py("stats_main.py", "--eval-dir", "eval3", "--out", "stats3"),
                                  py("diag_results.py", "--eval-dir", "eval3", "--out", "stats3"),
                                  py("tail_sens.py"),
                                  py("as3_eval.py"),
                                  py("explore_runs.py", "*_main", "--thr-file", "recal.json", "--out", "explore3",
                                     "--summary", "explore_all.csv", "--skip-done"),
                                  py("explore_summary.py", "explore3")], "post", after=("main",), est=600),
              cjob("post_lodo", [ev("cic2018_lodo_*_lodo", "eval_lodo", "--n-chance", "200"),
                                 py("compare_ext.py", "--only", "lodo")], "post", after=("lodo",), est=60),
              cjob("post_xcal", [ev("cic2018_xcal_*_xcal", "eval_xcal_val", "--n-chance", "0"),
                                 ev("cic2018_xcal_*_xcal", "eval_xcal_cal", "--n-chance", "0", "--thr-file", "cal.json"),
                                 py("compare_ext.py", "--only", "xcal")], "post", after=("xcal",), est=60),
              cjob("post_xai", [py("xai_summary.py")], "post", after=("xai",), est=10, heavy=False),
              cjob("post_dport", [ev("*_flow_*_dport", "eval_dport", "--n-chance", "0"), py("compare_ext.py", "--only", "dport")],
                   "post", after=("abl_dport",), est=60),
              cjob("post_guard", [ev("cic2018_fold*_g*_guard", "eval_guard", "--n-chance", "0"), py("compare_ext.py", "--only", "guard")],
                   "post", after=("sens_guard",), est=60),
              # ablasyonlar (beacon, W): eşikler report.json (K55 sonrası kod), referans eval3 (pencere koşularında eval2 ile aynı)
              cjob("post_abl", [py("evaluate_runs.py", "*_abl", "--out", "eval_abl", "--summary", "summary_abl.csv",
                                   "--n-chance", "0", "--skip-done"),
                                py("abl_compare.py")], "post", after=("abl_beacon", "abl_W", "main"), est=120),
              cjob("post_L", [ev("*_W300L[15]0_lstm_*_abl", "eval_L", "--n-chance", "0"),
                              py("compare_ext.py", "--only", "L")], "post", after=("abl_L",), est=30),
              cjob("post_xaif", [py("xai_faith_summary.py")], "post", after=("xai_faith",), est=5, heavy=False)]
    else:
        raise SystemExit(f"bilinmeyen aşama: {stage}")
    return J


def jobs_for(stage):
    if stage in ("abl_beacon", "abl_W"):
        return abl_jobs(stage)
    if stage not in ("main", "sens_epochs"):
        return ext_jobs(stage)
    J = []
    for ds, fold in SPECS:
        for s in SENSORS:
            for ctx, dets in (("flow", ("if", "ecod", "ae", "maxz")), ("window", ("if", "ecod", "ae", "lstm", "maxz"))):
                for det in dets:
                    if stage == "main":
                        seeds, tag, extra, mult = (SEEDS if det in ("if", "ae", "lstm") else (11,)), "main", [], 1.0
                    elif stage == "sens_epochs":
                        if det not in ("ae", "lstm"):
                            continue
                        seeds, tag, extra, mult = (11,), "ep200", ["--epochs", "200", "--patience", "10"], 4.0
                    else:
                        raise SystemExit(f"bilinmeyen aşama: {stage}")
                    for seed in seeds:
                        c = "flow" if ctx == "flow" else ("W300L30" if det == "lstm" else "W300")
                        rid = f"{ds}_{fold}_{s}_{c}_{det}_s{seed}_{tag}"
                        args = [ds, fold, s, ctx, det, "--seed", str(seed), "--mode", "full", "--tag", tag] + extra
                        J.append(dict(id=rid, args=args, heavy=(ds == "cic2018" and ctx == "flow"), stage=stage,
                                      est=est_min(ds, fold, ctx, det, mult), after=set()))
    return J


def order_jobs(stages, make):
    """Aşama sırasıyla iş listesi; her post işi ön koşul aşaması(ları)nın hemen arkasına. Ön koşul aşaması seçilmemiş post
    işleri listeye alınmaz (seçilmemiş aşama "tamam" sayılmasın) ve ekrana yazılır. run_main ve run_k65 ortak kullanır."""
    post = make("post") if "post" in stages else []
    # K90: post işlerinin kendi aşamaları (ör. run_k65'te "k65_post") seçilmiş sayılır; yoksa onlara bağlı karşılaştırma
    # işi (k65_compare_r2 <- k65_post) hep "ön koşul seçilmedi" diye atlanıyordu.
    sel = set(stages) | {j["stage"] for j in post}
    jobs, seen = [], set()
    for st in [x for x in stages if x != "post"]:
        jobs += sorted(make(st), key=lambda j: -j["est"])
        seen.add(st)
        jobs += [j for j in post if j["after"] <= seen and j not in jobs]
    skipped = [j for j in post if j not in jobs and not j["after"] <= sel]
    jobs += [j for j in post if j not in jobs and j not in skipped]
    if skipped:
        print("atlandı (ön koşul aşaması seçilmedi): " + ", ".join(f"{j['id']}<-{sorted(j['after'])}" for j in skipped))
    return jobs


def done(rid):
    if (OUT / "post_done" / rid).exists():
        return True
    d = ROOT / "results/runs" / rid
    try:
        rep = json.loads((d / "report.json").read_text())
        if "test_n" not in rep:
            return False
        import pyarrow.parquet as pq
        return pq.read_metadata(d / "scores_test.parquet").num_rows == rep["test_n"]
    except Exception:
        return False


class Runner:
    def __init__(self, jobs, workers):
        self.failed = set()
        self.pending = list(jobs)
        self.left = {}
        for j in jobs:
            self.left[j["stage"]] = self.left.get(j["stage"], 0) + 1
        self.lock = threading.Lock()
        self.heavy_busy = False
        self.procs = set()
        self.stop = False
        self.n_ok = self.n_err = 0

    def log(self, msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        with self.lock:
            with open(OUT / "run_main.log", "a") as f:
                f.write(line + "\n")
        try:
            print(line, flush=True)
        except (BrokenPipeError, OSError):
            pass

    def take(self):
        blocked = []
        with self.lock:
            changed = True
            while changed:                                   # zincirleme: bloke edilen işin aşaması da "hatalı" sayılır
                changed = False
                for j in [x for x in self.pending if set(x.get("after", ())) & self.failed]:
                    self.pending.remove(j)
                    self.left[j["stage"]] -= 1
                    self.failed.add(j["stage"])
                    self.n_err += 1
                    blocked.append((j, sorted(set(j["after"]) & self.failed)))
                    changed = True
            res = None
            for i, j in enumerate(self.pending):
                if j["heavy"] and self.heavy_busy:
                    continue
                if any(self.left.get(st, 0) > 0 for st in j.get("after", ())):
                    continue  # bağımlı olduğu aşama(lar) bitmedi
                if j["heavy"]:
                    self.heavy_busy = True
                res = (self.pending.pop(i), 0)
                break
            if res is None:
                res = (None, len(self.pending))
        for j, why in blocked:
            self.log(f"BLOKE {j['id']} (bağımlı aşamada hata: {why})")
        return res

    def worker(self):
        while not self.stop:
            j, left = self.take()
            if j is None:
                if left == 0:
                    return
                time.sleep(20)  # kalan işler ağır iş ya da bağımlılık bekliyor
                continue
            t0 = time.time()
            self.log(f"START {j['id']}")
            (OUT / "logs").mkdir(parents=True, exist_ok=True)
            rc = -1
            try:
                with open(OUT / "logs" / f"{j['id']}.log", "w") as lf:
                    cmd = j["cmd"] if "cmd" in j else [PY, "-I", "scripts/train_detect.py"] + j["args"]
                    p = subprocess.Popen(cmd, cwd=REPO, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
                    with self.lock:
                        self.procs.add(p)
                    rc = p.wait()
                    with self.lock:
                        self.procs.discard(p)
            except Exception as e:  # noqa: BLE001 — bir işin hatası kuyruğu durdurmasın
                self.log(f"İSTİSNA {j['id']}: {e!r}")
            if "cmd" in j and rc == 0 and not self.stop:
                (OUT / "post_done").mkdir(parents=True, exist_ok=True)
                (OUT / "post_done" / j["id"]).write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
            ok = rc == 0 and not self.stop and done(j["id"])
            with self.lock:                                  # tamamlanma ve hata durumu AYNI kilit içinde güncellenir
                if j["heavy"]:
                    self.heavy_busy = False
                if not ok and not self.stop:
                    self.failed.add(j["stage"])             # bu aşamaya bağlı işler çalıştırılmaz (eksik sonuçla analiz olmasın)
                self.left[j["stage"]] -= 1
                if ok:
                    self.n_ok += 1
                elif not self.stop:
                    self.n_err += 1
            dur = (time.time() - t0) / 60
            if self.stop:
                self.log(f"DURDU {j['id']} (rc={rc}, {dur:.1f} dk)")
                return
            if ok:
                self.log(f"OK    {j['id']} ({dur:.1f} dk)")
            else:
                self.log(f"HATA  {j['id']} (rc={rc}, {dur:.1f} dk) -> logs/{j['id']}.log")

    def terminate(self, *_):
        self.stop = True
        with self.lock:
            for p in list(self.procs):
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="main,sens_epochs,abl_beacon,abl_W,prep,lodo,xcal,xai,abl_dport,sens_guard,abl_L,xai_faith,post")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--require-enabled", action="store_true", help="systemd: ENABLED dosyası yoksa çık")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.require_enabled and not (OUT / "ENABLED").exists():
        print("ENABLED yok; çıkılıyor.")
        return 0
    stages = a.stages.split(",")
    jobs = order_jobs(stages, jobs_for)
    todo = [j for j in jobs if not done(j["id"])]
    tot = sum(j["est"] for j in todo)
    print(f"iş: {len(jobs)} toplam, {len(jobs) - len(todo)} tamam, {len(todo)} kalan; "
          f"tahmini {tot / 60:.0f} sa iş / {a.workers} işçi ≈ {tot / 60 / a.workers:.0f} sa (kaba)")
    if a.dry_run:
        for j in todo[:8]:
            print(f"  {j['est']:>5.0f} dk {'AĞIR' if j['heavy'] else '    '} {j['id']}  {' '.join(j.get('args', ['(komut işi)']))}")
        print("  ...")
        return 0
    lockf = open(OUT / "run_main.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("HATA: başka bir run_main çalışıyor.")
    r = Runner(todo, a.workers)
    signal.signal(signal.SIGTERM, r.terminate)
    signal.signal(signal.SIGINT, r.terminate)
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    r.log(f"BAŞLA aşamalar={a.stages} kalan={len(todo)} işçi={a.workers} commit={head}")
    th = [threading.Thread(target=r.worker) for _ in range(a.workers)]
    for t in th:
        t.start()
    for t in th:
        while t.is_alive():
            t.join(timeout=1)
    r.log(f"BİTTİ ok={r.n_ok} hata={r.n_err} durduruldu={r.stop}")
    if not r.stop and r.n_err == 0 and (OUT / "ENABLED").exists():
        (OUT / "ENABLED").unlink()
        r.log("Kuyruk tamamlandı; ENABLED silindi.")
    return 0 if r.n_err == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
