#!/usr/bin/env python3
"""KEŞİFSEL analizler (plan v1.0'da YOK; sonuçlar görüldükten sonra eklendi — sapma kaydı 2026-11-15, K53).

Ana sonuçları değiştirmez; onların yorumlanması için üç soru:
  (a) Yanlış alarmlar nereden geliyor? B=5 eşiğinde yanlış alarm olaylarının ayrıştırılması: host'un günün ilk 60 dk'sı
      (ısınma; eğitimde dışlanan, testte tutulan pencereler), güne göre, host yoğunlaşması, epizod host'larında alan dışı
      ("yan etki") alarmlar; doğrulama→test eşik aşım oranı; tespitlerin ısınma dönemine düşen payı.
  (b) Host permütasyonu şans kontrolü: alarmlar saldırıya karışan host'larda mı yoğunlaşıyor? Host kimlikleri rastgele
      değiştirilir (zamanlar sabit); tespit oranı ve RMST60'ın permütasyon dağılımı. Uzun epizodlarda dairesel zaman
      kaydırmasının (K49) ayırt edemediği durumu sınar.
  (c) "Kâhin" eşit yanlış alarm karşılaştırması: eşik, TEST gününde gerçekleşen yanlış alarm olayı/saat = B olacak şekilde
      seçilir (test etiketleri kullanılır -> operasyonel olarak uygulanamaz; yalnızca yapılandırmaları eşit yanlış alarm
      hacminde karşılaştırmak için). TTD tablosu ttdx_<run_id>.parquet (variant = oracle).
Kullanım: .venv/bin/python -u -I scripts/explore_runs.py 'cic2018_*_main' [--budget 5] [--n-perm 1000] [--skip-done]
Çıktı: /data/results/explore/<run_id>.json, ttdx_<run_id>.parquet, <özet>.csv
"""
import argparse
import glob
import json
import os
import pathlib
import sys
import time

import numpy as np
import pandas as pd

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from yltez.evaluate import GRACE, alarm_events, alarm_hits, classify_events, host_windows, ttd_table  # noqa: E402
from yltez.episodes_hosts import episodes_with_hosts  # noqa: E402
from evaluate_runs import TEST_DAYS, test_hours  # noqa: E402

TOPK = 300_000
FA_KINDS = ("false",)  # K65 R2: --fa-incl-ignore -> ("false", "ignore")
WARM = 3600.0


def long_hosts(sc):
    a = sc[["day", "t", "h1"]].rename(columns={"h1": "host"})
    b = sc.loc[sc["h2"].notna(), ["day", "t", "h2"]].rename(columns={"h2": "host"})
    x = pd.concat([a, b], ignore_index=True)
    return x[x["host"].notna()]


def rmst60(ttd):
    return float(np.mean(np.minimum(ttd, 3600.0))) if len(ttd) else float("nan")


def false_events(sub, thr, eps, refractory):
    ev = alarm_events(sub, thr, refractory)
    kinds = classify_events(ev, eps).to_numpy() if len(ev) else np.array([], dtype=object)
    return ev, kinds


def oracle_threshold(sub, eps, hours, budget, refractory):
    """Testte gerçekleşen yanlış alarm olayı/saat <= budget olan en küçük eşik (aday: en yüksek TOPK skor).
    Not (K70): ikili arama FA sayısının eşikle monoton olduğunu varsayar; bekleme süreli olay birleştirme bunu bozabilir.
    Etki scripts/check_oracle.py ile ölçüldü (174 koşu: daha düşük uygun eşik 1 koşuda; tespit değişmez, RMST60 <= 1 dk)."""
    cand = np.unique(sub["score"].to_numpy())
    lo, hi = 0, len(cand) - 1

    def fa(i):
        _, k = false_events(sub, cand[i], eps, refractory)
        return np.isin(k, FA_KINDS).sum() / hours
    if fa(hi) > budget:
        return float(np.nextafter(cand[hi], np.inf)), True
    if fa(lo) <= budget:
        return float(cand[lo]), False  # aday kümesi yetmedi (çok az alarm); mümkün olan en düşük eşik
    while lo < hi:
        mid = (lo + hi) // 2
        if fa(mid) <= budget:
            hi = mid
        else:
            lo = mid + 1
    return float(cand[lo]), True


def host_perm(hits, eps, population, n_perm, seed):
    """Host permütasyonu: gözlenen ve permütasyon altındaki tespit oranı / RMST60 (TTD ilk eşik aşımı, temas alanı)."""
    win = host_windows(eps, GRACE, "contact")
    if not len(win):
        return None
    pop = sorted(set(population) | set(win["host"]))
    gi = {h: i for i, h in enumerate(pop)}
    times = {h: np.sort(g.to_numpy(float)) for h, g in hits.groupby("host")["t"]} if len(hits) else {}
    W, G = len(win), len(pop)
    F = np.full((W, G), np.inf)
    lo, hi, t0 = win["lo"].to_numpy(float), win["hi"].to_numpy(float), win["t0"].to_numpy(float)
    for h, ts in times.items():
        j = gi[h]
        k = np.searchsorted(ts, lo, side="left")
        ok = k < len(ts)
        first = np.where(ok, ts[np.minimum(k, len(ts) - 1)], np.inf)
        F[:, j] = np.where(first <= hi, first - t0, np.inf)
    wh = win["host"].map(gi).to_numpy()
    ep_codes, ep_index = pd.factorize(win["ep_id"])
    n_ep = len(ep_index)

    def stats(col):
        v = F[np.arange(W), col]
        ttd = np.full(n_ep, np.inf)
        np.minimum.at(ttd, ep_codes, v)
        return float(np.isfinite(ttd).mean()), rmst60(ttd)
    obs_det, obs_rm = stats(wh)
    rng = np.random.default_rng(seed)
    dets, rms = np.empty(n_perm), np.empty(n_perm)
    for i in range(n_perm):
        perm = rng.permutation(G)
        dets[i], rms[i] = stats(perm[wh])
    return dict(n_hosts=G, obs_det=obs_det, perm_det_mean=float(dets.mean()), perm_det_p95=float(np.quantile(dets, 0.95)),
                p_det=float((1 + (dets >= obs_det).sum()) / (1 + n_perm)),
                obs_rmst60_min=obs_rm / 60, perm_rmst60_mean_min=float(rms.mean() / 60),
                p_rmst=float((1 + (rms <= obs_rm).sum()) / (1 + n_perm)))


def explore(rd, budget, n_perm, thr_file=None, out_dir="explore"):
    cfg = json.loads((rd / "config.json").read_text())
    rep = json.loads((rd / "report.json").read_text())
    if thr_file is None and (rd / "recal.json").exists():
        thr_file = "recal.json"  # K72
    if thr_file:
        rep["thresholds"] = json.loads((rd / thr_file).read_text())["thresholds"]
    refr = float(cfg.get("refractory", 300.0))
    sc = pd.read_parquet(rd / "scores_test.parquet")
    sc = sc[np.isfinite(sc["score"])].reset_index(drop=True)
    eps = episodes_with_hosts(cfg["ds"], TEST_DAYS[(cfg["ds"], cfg["fold"])])
    hours = test_hours(sc)
    thr = float(rep["thresholds"][str(float(budget))])
    lh = long_hosts(sc)
    first_seen = lh.groupby(["day", "host"])["t"].min()
    population = sorted(lh["host"].unique())
    # adaylar: en yüksek TOPK skor ve kalibre eşiğin üstündeki bütün örnekler
    s = sc["score"].to_numpy()
    kth = np.partition(s, -min(TOPK, len(s)))[-min(TOPK, len(s))]
    sub = sc[s >= min(kth, thr)]
    out = dict(run_id=rep["run_id"], ds=cfg["ds"], fold=cfg["fold"], sensor=cfg["sensor"], context=cfg["context"], det=cfg["det"],
               seed=cfg["seed"], budget=budget, test_hours=hours, n_hosts=len(population), n_episodes=int(len(eps)))
    # ---- (a) yanlış alarm ayrıştırması (kalibre eşik)
    ev, kinds = false_events(sub, thr, eps, refr)
    f = ev[np.isin(kinds, FA_KINDS)].copy()
    fa = dict(events=int(len(ev)), true=int((kinds == "true").sum()), ignore=int((kinds == "ignore").sum()), false=int(len(f)),
              fa_per_hour=float(len(f) / hours))
    if len(f):
        fs = first_seen.reindex(pd.MultiIndex.from_frame(f[["day", "host"]])).to_numpy()
        warm = (f["t"].to_numpy(float) - fs) < WARM
        ep_hosts = set().union(*eps["hosts"]) if len(eps) else set()
        vc = f["host"].value_counts()
        fa.update(warm_share=float(warm.mean()), fa_per_hour_nowarm=float((~warm).sum() / hours),
                  collateral_share=float(f["host"].isin(ep_hosts).mean()), hosts_with_false=int(vc.size),
                  top5_host_share=float(vc.head(5).sum() / len(f)),
                  by_day={d: round(float(n / max(1e-9, (sc.loc[sc["day"] == d, "t"].max() - sc.loc[sc["day"] == d, "t"].min()) / 3600)), 2)
                          for d, n in f["day"].value_counts().items()})
    # doğrulama -> test eşik aşım oranı (bekleme süresinden bağımsız; test: epizod dışı benign örnekler)
    try:
        v = pd.read_parquet(rd / "scores_val.parquet", columns=["score"])["score"].to_numpy()
        ben = sc[sc["cls"] == "benign"]
        if len(eps):
            w = host_windows(eps, GRACE, "wide")
            m = ben[["h1", "t"]].reset_index().merge(w, left_on="h1", right_on="host")
            inside = m.loc[(m["t"] >= m["lo"]) & (m["t"] <= m["hi"]), "index"].unique()
            ben = ben.drop(index=inside)
        pv, pt = float((v >= thr).mean()), float((ben["score"].to_numpy() >= thr).mean())
        fa.update(exceed_val=pv, exceed_test_benign=pt, exceed_ratio=(pt / pv if pv > 0 else None))
    except Exception as e:  # noqa: BLE001
        fa["exceed_error"] = repr(e)
    out["fa"] = fa
    # ---- tespitlerin ısınma payı (kalibre eşik)
    hits = alarm_hits(sub, thr)
    tt = ttd_table(eps, hits)
    det = tt["detected"].to_numpy(bool)
    out["cal"] = dict(det_rate=float(det.mean()) if len(det) else None, rmst60_min=rmst60(tt["ttd"].to_numpy(float)) / 60 if len(det) else None)
    if len(eps) and det.any():
        e2 = eps.set_index("ep_id").loc[tt.loc[det, "ep_id"]]
        fs_sub = first_seen.reindex(pd.MultiIndex.from_arrays([e2["day"], e2["subject"]])).to_numpy()
        ta = e2["t0"].to_numpy(float) + tt.loc[det, "ttd"].to_numpy(float)
        out["cal"]["det_in_subject_warmup_share"] = float(np.nanmean((ta - fs_sub) < WARM))
        out["cal"]["episodes_starting_in_warmup_share"] = float(np.nanmean(
            (eps["t0"].to_numpy(float) - first_seen.reindex(pd.MultiIndex.from_arrays([eps["day"], eps["subject"]])).to_numpy()) < WARM))
    # ---- (b) host permütasyonu (kalibre eşik)
    out["perm_cal"] = host_perm(hits, eps, population, n_perm, cfg["seed"]) if len(eps) else None
    # ---- (c) kâhin eşik
    thr_o, exact = oracle_threshold(sub, eps, hours, budget, refr)
    evo, ko = false_events(sub, thr_o, eps, refr)
    hits_o = alarm_hits(sub, thr_o)
    tto = ttd_table(eps, hits_o)
    out["oracle"] = dict(threshold=thr_o, exact=bool(exact), fa_per_hour=float(np.isin(ko, FA_KINDS).sum() / hours),
                         det_rate=float(tto["detected"].mean()) if len(tto) else None,
                         rmst60_min=rmst60(tto["ttd"].to_numpy(float)) / 60 if len(tto) else None)
    out["perm_oracle"] = host_perm(hits_o, eps, population, n_perm, cfg["seed"] + 1) if len(eps) else None
    od = ROOT / "results" / out_dir
    od.mkdir(parents=True, exist_ok=True)
    if len(tto):
        tto.assign(arm="main", budget=str(float(budget)), variant="oracle").merge(
            eps[["ep_id", "group", "subject", "day", "n_hosts"]], on="ep_id", how="left").to_parquet(od / f"ttdx_{rep['run_id']}.parquet", index=False)
    (od / f"{rep['run_id']}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    return out


def flat(o):
    r = {k: o[k] for k in ("run_id", "ds", "fold", "sensor", "context", "det", "seed", "test_hours", "n_hosts", "n_episodes")}
    for sec in ("fa", "cal", "perm_cal", "oracle", "perm_oracle"):
        for k, v in (o.get(sec) or {}).items():
            if not isinstance(v, dict):
                r[f"{sec}.{k}"] = v
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern", nargs="?", default="*_main")
    ap.add_argument("--budget", type=float, default=5.0)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--summary", default="explore_summary.csv")
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--thr-file", default=None)
    ap.add_argument("--out", default="explore")
    ap.add_argument("--fa-incl-ignore", action="store_true",
                    help="K65 R2: yoksay sınıfındaki kayıtlara düşen alarmlar da yanlış alarm sayılır (bağlamlar arası tutarlı kapsam)")
    a = ap.parse_args()
    global FA_KINDS
    if a.fa_incl_ignore:
        FA_KINDS = ("false", "ignore")
    od = ROOT / "results" / a.out
    od.mkdir(parents=True, exist_ok=True)
    runs = [pathlib.Path(p) for p in sorted(glob.glob(str(ROOT / "results/runs" / a.pattern)))]
    runs = [r for r in runs if (r / "scores_test.parquet").exists()]
    print(f"{len(runs)} koşu (desen {a.pattern})", flush=True)
    rows, n_err = [], 0
    for k, rd in enumerate(runs, 1):
        t0 = time.time()
        js = od / f"{rd.name}.json"
        try:
            if a.skip_done and js.exists():
                o, tag = json.loads(js.read_text()), "ATLA"
            else:
                o, tag = explore(rd, a.budget, a.n_perm, a.thr_file, a.out), "OK  "
            rows.append(flat(o))
            print(f"{tag} [{k}/{len(runs)}] {rd.name} ({time.time() - t0:.0f} sn) FA={o['fa']['fa_per_hour']:.1f}/sa "
                  f"ısınma={o['fa'].get('warm_share', float('nan')):.2f} kâhinFA={o['oracle']['fa_per_hour']:.1f}", flush=True)
        except Exception as e:  # noqa: BLE001
            n_err += 1
            print(f"HATA [{k}/{len(runs)}] {rd.name}: {e!r}", flush=True)
    if rows:
        pd.DataFrame(rows).to_csv(od / a.summary, index=False)
    print(f"BİTTİ: {len(runs) - n_err}/{len(runs)} -> {od / a.summary}", flush=True)
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
