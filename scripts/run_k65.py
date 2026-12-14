#!/usr/bin/env python3
"""K65 Faz 2 kuyruğu (KEŞİFSEL; sapma kaydı 2026-12-12): run_main.py'nin kaldığı yerden devam eden yürütücüsünü kullanır,
ayrı günlük/işaret dizini: /data/results/k65q (run_main.log, logs/, post_done/).

Aşamalar (sırayla; değerlendirme işleri bağlı aşamanın arkasından):
  k65_rule      B10 kural tabanlı referanslar: 3 kat × 2 sensör × {rule_fail, rule_fanout, rule_beacon, rule_period}
  k65_thinprep  B6 C2 inceltme: inceltilmiş akışlar (k65_thin_c2.py) ...
  k65_thinfeat  ... ve varyant başına pencere + beacon öznitelikleri (YL_DATA=<varyant kökü>)
  k65_thin      B6 eğitim + 5 varyantla skorlama (fold2, pencere): IF×5, ECOD, AE×5, max-|z|, LSTM (tohum 11), rule_beacon,
                rule_period
  k65_cf        B9 ortak öznitelik (pencere): 3 kat × 2 sensör × {IF×5, ECOD, AE×5, max-|z|}
  k65_nxprep    B7 kirli eğitim bölmeleri (make_splits --no-exclusion --suffix _nx; fold1, fold2)
  k65_nx        B7: pencere {IF×5, ECOD, AE×5, max-|z|} + akış {IF, ECOD, max-|z|, AE} (akışta tohum 11)
  k65_seq       B8 sekans girdili Dense AE: L ∈ {10, 30} × 3 kat × 2 sensör × tohum {11, 23, 37}
  post          değerlendirmeler (evaluate_runs, explore_runs) ve k65_compare.py
  k65_hrel      K69 B11 host-göreli skor (keşifsel; varsayılan listede YOK): CTU-13 s09 + 3 kat × 2 sensör, pencere,
                {IF, AE, Deep SVDD} × tohum {11, 23, 37} + {ECOD, max-|z|, rule_beacon} × 11; --host-rel, etiket k65hrel
  k65_hrel_post evaluate_runs + explore_runs (ham ve __hrel) -> eval_b11 / explore_b11
  k65_hrel_cmp  b11_compare.py + ctu13_report (ham, __hrel)
  Çalıştırma: run_k65.py --stages k65_hrel,k65_hrel_post,k65_hrel_cmp
Kullanım (tmux içinde):  .venv/bin/python -u -I scripts/run_k65.py [--stages ...] [--workers 2] [--dry-run]
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_main as rm  # noqa: E402

rm.OUT = rm.ROOT / "results/k65q"
THIN = str(rm.ROOT / "k65/thin")  # YL_DATA köküne göre (varsayılan /data/k65/thin)
VARIANTS = ("k0", "k60", "k300", "k900", "j300")
SEEDS3 = (11, 23, 37)
DEFAULT = ("k65_rule,k65_thinprep,k65_thinfeat,k65_thin,k65_cf,k65_nxprep,k65_nx,k65_seq,"
           "k65_r2incl,k65_r2,k65_figs,k65_last,k65_dsvdd,post")  # R2 + ESWA paketi (13 Ara) sona eklendi


def jobs(stage):
    J, S, T = [], rm.SEEDS, rm.tjob
    if stage == "k65_rule":
        for ds, fold in rm.SPECS:
            for s in rm.SENSORS:
                for det in ("rule_fail", "rule_fanout", "rule_beacon", "rule_period"):
                    J.append(T(ds, fold, s, "window", det, 11, "k65rule", stage, beacon="both" if det == "rule_period" else "ext",
                               mult=0.3))
    elif stage == "k65_thinprep":
        J.append(rm.cjob("k65_thin_flows", [rm.py("k65_thin_c2.py", "--out", THIN)], stage, est=30))
    elif stage == "k65_thinfeat":
        for v in VARIANTS:
            for s in rm.SENSORS:
                env = f"YL_DATA={THIN}/{v}"
                J.append(rm.cjob(f"k65_feat_{v}_{s}",
                                 [f"{env} " + rm.py("window_features.py", "cic2018", s, "Friday-02-03-2018", "--W", "300"),
                                  f"{env} " + rm.py("beacon_features.py", "cic2018", s, "Friday-02-03-2018")],
                                 stage, after=("k65_thinprep",), est=40, heavy=False))
    elif stage == "k65_thin":
        tv = ",".join(f"{v}={THIN}/{v}" for v in VARIANTS)
        for s in rm.SENSORS:
            for det, seeds in (("if", S), ("ecod", (11,)), ("ae", S), ("maxz", (11,)), ("lstm", (11,)),
                               ("rule_beacon", (11,)), ("rule_period", (11,))):
                for seed in seeds:
                    J.append(T("cic2018", "fold2", s, "window", det, seed, "k65thin", stage, extra=("--test-variants", tv),
                               beacon="both" if det == "rule_period" else "ext", mult=1.6, after=("k65_thinfeat",)))
    elif stage == "k65_cf":
        for ds, fold in rm.SPECS:
            for s in rm.SENSORS:
                for det, seeds in (("if", S), ("ecod", (11,)), ("ae", S), ("maxz", (11,))):
                    for seed in seeds:
                        J.append(T(ds, fold, s, "window", det, seed, "k65cf", stage, extra=("--common",)))
    elif stage == "k65_nxprep":
        J.append(rm.cjob("k65_nx_splits", [rm.py("make_splits.py", "cic2018", "--folds", "fold1,fold2", "--suffix", "_nx",
                                                 "--no-exclusion")], stage, est=30))
    elif stage == "k65_nx":
        for fold in ("fold1_nx", "fold2_nx"):
            for s in rm.SENSORS:
                for det, seeds in (("if", S), ("ecod", (11,)), ("ae", S), ("maxz", (11,))):
                    for seed in seeds:
                        J.append(T("cic2018", fold, s, "window", det, seed, "k65nx", stage, after=("k65_nxprep",)))
                for det in ("if", "ecod", "maxz", "ae"):
                    J.append(T("cic2018", fold, s, "flow", det, 11, "k65nx", stage, after=("k65_nxprep",)))
    elif stage == "k65_seq":
        for ds, fold in rm.SPECS:
            for s in rm.SENSORS:
                for L in (10, 30):
                    for seed in SEEDS3:
                        J.append(T(ds, fold, s, "window", "aeseq", seed, "k65seq", stage, L=L,
                                   mult={10: 0.7, 30: 1.5}[L] * (3.0 if ds == "cic2018" else 1.0)))
    elif stage == "k65_r2incl":   # R2 V19: akışta yoksay sınıfı dahil yanlış alarmla kâhin eşik (explore3_incl)
        J.append(rm.cjob("k65_r2_incl", [rm.py("explore_runs.py", "*_flow_*_main", "--thr-file", "recal.json", "--out", "explore3_incl",
                                              "--summary", "explore_incl.csv", "--n-perm", "20", "--skip-done", "--fa-incl-ignore")],
                         stage, est=120))
    elif stage == "k65_r2":       # R2 V19–V21 özetleri
        J.append(rm.cjob("k65_r2", [rm.py("k65_r2.py")], stage, after=("k65_r2incl",), est=20, heavy=False))
    elif stage == "k65_figs":     # şekil 1–4 metinle aynı etiketlerle (max-|z|)
        J.append(rm.cjob("k65_figs", [rm.py("make_figures.py", "--lang", "tr"), rm.py("make_figures.py", "--lang", "en")], stage,
                         est=10, heavy=False))
    elif stage == "k65_last":     # V23: son pencere skoru (aynı model, kardeş koşu __last); L=30; LSTM tohum 11, aeseq 11/23/37
        for ds, fold in rm.SPECS:
            for s in rm.SENSORS:
                for det, seeds in (("lstm", (11,)), ("aeseq", SEEDS3)):
                    for seed in seeds:
                        J.append(T(ds, fold, s, "window", det, seed, "k65last", stage, extra=("--last-step",), L=30,
                                   mult=1.1 if det == "lstm" else 1.5 * (3.0 if ds == "cic2018" else 1.0)))
    elif stage == "k65_dsvdd":    # V24: Deep SVDD, iki bağlam, tohum 11/23/37
        for ds, fold in rm.SPECS:
            for s in rm.SENSORS:
                for ctx in ("flow", "window"):
                    for seed in SEEDS3:
                        J.append(T(ds, fold, s, ctx, "dsvdd", seed, "k65dsvdd", stage, mult=4.0 if ctx == "flow" else 2.0))
    elif stage == "k65_hrel":     # K69 B11: host-göreli skor (eğitim yeniden; ham skor + __hrel kardeş koşu)
        B11 = (("if", SEEDS3), ("ae", SEEDS3), ("dsvdd", SEEDS3), ("ecod", (11,)), ("maxz", (11,)), ("rule_beacon", (11,)))
        for ds, fold, sensors in [("ctu13", "s09", ("zeek",))] + [(d, f, rm.SENSORS) for d, f in rm.SPECS]:
            for s in sensors:
                for det, seeds in B11:
                    for seed in seeds:
                        J.append(T(ds, fold, s, "window", det, seed, "k65hrel", stage, extra=("--host-rel",),
                                   mult=(2.0 if det == "dsvdd" else 1.2) * (0.3 if det.startswith("rule") else 1.0)))
    elif stage == "k65_hrel_post":
        ev = lambda pat, summ: rm.py("evaluate_runs.py", pat, "--arms", "main", "--out", "eval_b11", "--summary", summ,  # noqa: E731
                                     "--skip-done", "--n-chance", "200")
        ex = lambda pat, summ: rm.py("explore_runs.py", pat, "--out", "explore_b11", "--summary", summ, "--skip-done")  # noqa: E731
        J += [rm.cjob("b11_eval", [ev("*_k65hrel", "summary_b11_raw.csv"), ev("*_k65hrel__hrel", "summary_b11_hrel.csv")],
                      stage, after=("k65_hrel",), est=60),
              rm.cjob("b11_explore", [ex("*_k65hrel", "explore_b11_raw.csv"), ex("*_k65hrel__hrel", "explore_b11_hrel.csv")],
                      stage, after=("k65_hrel",), est=90)]
    elif stage == "k65_hrel_cmp":
        rep = lambda suf: rm.py("ctu13_report.py", "s09", "--suffix", suf, "--eval", "eval_b11", "--explore", "explore_b11")  # noqa: E731
        J.append(rm.cjob("b11_compare", [rm.py("b11_compare.py"), rep("_k65hrel"), rep("_k65hrel__hrel")], stage,
                         after=("k65_hrel", "k65_hrel_post"), est=10, heavy=False))
    elif stage == "post":
        ev = lambda pat, out, summ, *x: rm.py("evaluate_runs.py", pat, "--arms", "main", "--out", out, "--summary", summ,  # noqa: E731
                                              "--skip-done", *x)
        ex = lambda pat, out, summ: rm.py("explore_runs.py", pat, "--out", out, "--summary", summ, "--skip-done")  # noqa: E731
        # değerlendirmeler "k65_post" aşamasında; karşılaştırma ("k65_final") hepsi bitince çalışır (yarış olmasın)
        P = "k65_post"
        J += [rm.cjob("k65_post_rule", [ev("*_k65rule", "eval_k65", "summary_rule.csv", "--n-chance", "200"),
                                        ex("*_k65rule", "explore_k65", "explore_rule.csv")], P, after=("k65_rule",), est=40),
              rm.cjob("k65_post_thin", [ev("*_k65thin__*", "eval_k65", "summary_thin.csv", "--n-chance", "0"),
                                        ex("*_k65thin__*", "explore_k65", "explore_thin.csv")], P, after=("k65_thin",), est=60),
              rm.cjob("k65_post_cf", [ev("*_k65cf", "eval_k65", "summary_cf.csv", "--n-chance", "0")], P, after=("k65_cf",),
                      est=30),
              rm.cjob("k65_post_nx", [ev("*_k65nx", "eval_k65", "summary_nx.csv", "--n-chance", "0"),
                                      ex("*_k65nx", "explore_k65", "explore_nx.csv")], P, after=("k65_nx",), est=60),
              rm.cjob("k65_post_seq", [ev("*_k65seq", "eval_k65", "summary_seq.csv", "--n-chance", "200")], P,
                      after=("k65_seq",), est=40),
              rm.cjob("k65_post_last", [ev("*_k65last__last", "eval_k65", "summary_last.csv", "--n-chance", "200"),
                                        ex("*_k65last__last", "explore_k65", "explore_last.csv"),
                                        ex("*_W300L30_aeseq_*_k65seq", "explore_k65", "explore_seq.csv")], P, after=("k65_last",),
                      est=60),
              rm.cjob("k65_post_dsvdd", [ev("*_k65dsvdd", "eval_k65", "summary_dsvdd.csv", "--n-chance", "200"),
                                         ex("*_k65dsvdd", "explore_k65", "explore_dsvdd.csv")], P, after=("k65_dsvdd",), est=90),
              rm.cjob("k65_compare_r2", [rm.py("k65_compare.py")], "k65_final",
                      after=("k65_rule", "k65_thin", "k65_cf", "k65_nx", "k65_seq", "k65_last", "k65_dsvdd", P), est=10,
                      heavy=False)]
    else:
        raise SystemExit(f"bilinmeyen aşama: {stage}")
    return J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default=DEFAULT)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    rm.OUT.mkdir(parents=True, exist_ok=True)
    stages = a.stages.split(",")
    # Bir eğitim aşamasında eksik/hatalı koşu varsa o aşamanın değerlendirme işaretini ve karşılaştırmayı geçersiz kıl:
    # yeniden başlatmada eksikler tamamlanınca değerlendirme ve k65_compare yeniden çalışır.
    post_of = {"k65_rule": "k65_post_rule", "k65_thin": "k65_post_thin", "k65_cf": "k65_post_cf", "k65_nx": "k65_post_nx",
               "k65_seq": "k65_post_seq", "k65_last": "k65_post_last", "k65_dsvdd": "k65_post_dsvdd"}
    for st, pj in post_of.items():
        if st in stages and any(not rm.done(j["id"]) for j in jobs(st)):
            for m in (pj, "k65_compare_r2"):
                f = rm.OUT / "post_done" / m
                if f.exists() and not a.dry_run:
                    f.unlink()
                    print(f"işaret silindi (eksik koşu var: {st}): {f.name}")
    if "k65_hrel" in stages and any(not rm.done(j["id"]) for j in jobs("k65_hrel")):  # K69 B11: eksik koşu -> özetler yeniden
        for m in ("b11_eval", "b11_explore", "b11_compare"):
            f = rm.OUT / "post_done" / m
            if f.exists() and not a.dry_run:
                f.unlink()
                print(f"işaret silindi (eksik B11 koşusu): {f.name}")
    post = jobs("post") if "post" in stages else []
    J, seen = [], set()
    for st in [x for x in stages if x != "post"]:
        J += sorted(jobs(st), key=lambda j: -j["est"])
        seen.add(st)
        J += [j for j in post if j["after"] <= seen and j not in J]
    J += [j for j in post if j not in J]
    todo = [j for j in J if not rm.done(j["id"])]
    tot = sum(j["est"] for j in todo)
    print(f"K65 Faz 2: {len(J)} iş, {len(J) - len(todo)} tamam, {len(todo)} kalan; kaba tahmin {tot / 60:.0f} sa iş / "
          f"{a.workers} işçi ≈ {tot / 60 / a.workers:.0f} sa")
    if a.dry_run:
        for j in todo:
            print(f"  {j['stage']:<13} {j['est']:>5.0f} dk {'AĞIR' if j['heavy'] else '    '} {j['id']}")
        return 0
    import fcntl
    import signal
    import subprocess
    import threading
    lockf = open(rm.OUT / "run_k65.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("HATA: başka bir run_k65 çalışıyor.")
    r = rm.Runner(todo, a.workers)
    signal.signal(signal.SIGTERM, r.terminate)
    signal.signal(signal.SIGINT, r.terminate)
    head = subprocess.run(["git", "-C", str(rm.REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    r.log(f"BAŞLA K65 aşamalar={a.stages} kalan={len(todo)} işçi={a.workers} commit={head}")
    th = [threading.Thread(target=r.worker) for _ in range(a.workers)]
    for t in th:
        t.start()
    for t in th:
        while t.is_alive():
            t.join(timeout=1)
    r.log(f"BİTTİ ok={r.n_ok} hata={r.n_err} durduruldu={r.stop}")
    return 0 if r.n_err == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
