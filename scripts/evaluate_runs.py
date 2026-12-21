#!/usr/bin/env python3
"""Ana değerlendirme (ANALYSIS_PLAN §7–§9). Sadece plan dondurulduktan sonra üretilmiş scores_test.parquet dosyalarında çalışır.

Her koşu × bütçe × etiket kolu için:
  epizod: tespit oranı, RMST(15 dk, 60 dk), 1/5/15/60 dk içinde tespit oranı, epizod başına TTD (ttd_<koşu>.parquet)
          TTD türleri (variant): first (ana; ilk eşik aşımı, K43), oper (bekleme sonrası ilk alarm olayı),
          wide (karşı taraf host'lar bütün epizod boyunca; K46 duyarlılığı)
  şans  : alarm anları gün içinde dairesel kaydırıldığında tespit oranı (K49; etiket kolundan bağımsız)
  alarm : test süresinde saatlik yanlış alarm olayı (FA/saat), doğru/ignore/yanlış olay sayıları
  örnek : recall@bütçe, PR-AUC, ROC-AUC (ignore sınıfları hariç)
Etiket kolları (§10): main (inferred saldırı pozitif, attempted ignore) | noinf (inferred saldırı ignore)
                      | att_benign (attempted benign) | att_attack (attempted saldırı)
                      | nofix (duyarlılık 3: 2018 onarılmış PCAP kayıtları dışlanır; pencere: içinde böyle akış olan pencereler)
                      | noign (duyarlılık 8: çoğunluğu attempted/R3/R4 akışlarından oluşan saldırısız pencereler dışlanır)
                      | nosnap (K63, keşifsel: Zeek conn_long ara kayıtları dışlanır; yalnız akış, NFStream'de ara kayıt yok)
                      "Dışlanan" örnek değerlendirmeden tamamen çıkar (alarm, TTD, örnek metrikleri; FA/saat paydası kalan süre).
Kullanım: uv run python -I scripts/evaluate_runs.py [run_id_desen] [--arms main,noinf,att_benign,att_attack]
Çıktı: /data/results/eval/<run_id>.json, /data/results/eval/ttd_<run_id>.parquet, /data/results/eval/summary.csv
"""
import argparse
import glob
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from yltez.evaluate import (alarm_events, alarm_hits, chance_detection, classify_events, detection_rate_within,  # noqa: E402
                            rmst, ttd_table)
from yltez.episodes_hosts import episodes_with_hosts  # noqa: E402

TEST_DAYS = {("cic2017", "f17"): ["Tuesday-WorkingHours", "Wednesday-workingHours", "Thursday-WorkingHours", "Friday-WorkingHours"],
             ("cic2018", "fold1"): ["Thursday-01-03-2018"], ("cic2018", "fold2"): ["Friday-02-03-2018"]}
TEST_DAYS[("cic2018", "lodo")] = ["Wednesday-28-02-2018"]
TEST_DAYS[("cic2018", "xcal")] = ["Friday-02-03-2018"]
for _b in ("fold1", "fold2"):  # güvenlik payı duyarlılığı katları (fold1_g0 ...) ana katın test günlerini kullanır
    for _g in ("_g0", "_g30", "_g120"):
        TEST_DAYS[("cic2018", _b + _g)] = TEST_DAYS[("cic2018", _b)]
    TEST_DAYS[("cic2018", _b + "_nx")] = TEST_DAYS[("cic2018", _b)]  # K65 B7: etiket destekli dışlamasız eğitim
TEST_DAYS[("ctu13", "s09")] = ["s09"]  # K69: CTU-13 Senaryo 9; eğitim ve test aynı gün (zaman kesimi)
DSDIR = {"cic2017": "cic-ids2017", "cic2018": "cse-cic-ids2018", "ctu13": "ctu-13"}  # K69: CTU-13 dış doğrulama
HORIZONS = (60, 300, 900, 3600)


def arm_classes(sc, cfg, arm):
    """Etiket koluna göre örnek sınıfları (akış: m_inferred ve m_cls özellik dosyasından; pencere: m_attack_noninf_n)."""
    cls = sc["cls"].astype(object).to_numpy().copy()
    if cfg["context"] == "flow":
        d = DSDIR[cfg["ds"]]
        inf = np.zeros(len(sc), dtype=bool)
        for day, g in sc.groupby("day"):
            f = pd.read_parquet(ROOT / f"features/flow/{d}/{cfg['sensor']}/{day}.parquet", columns=["m_inferred"])
            inf[g.index] = f["m_inferred"].to_numpy()[g["row"].to_numpy()]
        if arm == "noinf":
            cls[(cls == "attack") & inf] = "uncertain"
        if arm == "att_benign":
            cls[cls == "attempted"] = "benign"
        if arm == "att_attack":
            cls[cls == "attempted"] = "attack"
    elif arm == "noinf":
        d = DSDIR[cfg["ds"]]
        for day, g in sc.groupby("day"):
            w = pd.read_parquet(ROOT / f"features/window/{d}/{cfg['sensor']}/{day}_W{cfg['W']}.parquet", columns=["m_attack_noninf_n"])
            ni = w["m_attack_noninf_n"].to_numpy()[g["row"].to_numpy()]
            sub = cls[g.index]
            sub[(sub == "attack") & (ni == 0)] = "uncertain"
            cls[g.index] = sub
    return cls


DROP_ARMS = ("nofix", "noign", "nosnap")


def fixed_files(ds, sensor, day):
    """K31: onarılmış/kırpılmış PCAP (makine kaydı) adları; ara birleşik sensör çıktısındaki fix_status'tan."""
    if ds != "cic2018":
        return set()
    p = ROOT / (f"interim/zeek/cse-cic-ids2018/{day}/parquet/conn.parquet" if sensor == "zeek"
                else f"interim/nfstream/cse-cic-ids2018/{day}.parquet")
    t = pq.read_table(p, columns=["src_file", "fix_status"]).to_pandas()
    return set(t.loc[t["fix_status"].fillna("") != "", "src_file"].unique())


def windows_touching(w_host, w_end, W, f_host, f_bucket):
    """Pencere (host, (m_end − W, m_end]) içinde işaretli akış (host, dakika kovası b; m_end = b·60) var mı."""
    out = np.zeros(len(w_host), dtype=bool)
    fb = pd.DataFrame({"h": f_host, "b": f_bucket}).drop_duplicates()
    by = {h: np.sort(g["b"].to_numpy()) for h, g in fb.groupby("h")}
    e = (np.asarray(w_end, float) / 60.0).round().astype(np.int64)
    k = int(round(W / 60.0))
    wh = pd.Series(np.asarray(w_host, dtype=object))
    for h, idx in wh.groupby(wh).groups.items():
        b = by.get(h)
        if b is None:
            continue
        idx = np.asarray(idx)
        out[idx] = np.searchsorted(b, e[idx], side="right") - np.searchsorted(b, e[idx] - k, side="right") > 0
    return out


def drop_mask(sc, cfg, arm):
    """DROP_ARMS: dışlanacak test örnekleri (True = dışla)."""
    d = DSDIR[cfg["ds"]]
    drop = np.zeros(len(sc), dtype=bool)
    for day, g in sc.groupby("day"):
        rows = g["row"].to_numpy()
        if cfg["context"] == "flow":
            if arm == "nosnap":
                f = pq.read_table(ROOT / f"features/flow/{d}/{cfg['sensor']}/{day}.parquet", columns=["m_kind"]).to_pandas()
                drop[g.index] = (f["m_kind"] == "snapshot").to_numpy()[rows]
            if arm == "nofix":
                fx = fixed_files(cfg["ds"], cfg["sensor"], day)
                if fx:
                    f = pq.read_table(ROOT / f"features/flow/{d}/{cfg['sensor']}/{day}.parquet", columns=["m_src_file"]).to_pandas()
                    drop[g.index] = f["m_src_file"].isin(fx).to_numpy()[rows]
            continue
        w = pq.read_table(ROOT / f"features/window/{d}/{cfg['sensor']}/{day}_W{cfg['W']}.parquet",
                          columns=["m_host", "m_end", "m_flows", "m_attack_n", "m_ignore_n"]).to_pandas()
        w = w.sort_values(["m_host", "m_end"], kind="mergesort").reset_index(drop=True)  # train_detect.load_day sırası
        if arm == "nosnap":
            continue
        if arm == "noign":
            m = (w["m_attack_n"].to_numpy() == 0) & (w["m_ignore_n"].to_numpy() > 0.5 * w["m_flows"].to_numpy())
        else:
            fx = fixed_files(cfg["ds"], cfg["sensor"], day)
            if not fx:
                continue
            f = pq.read_table(ROOT / f"features/flow/{d}/{cfg['sensor']}/{day}.parquet",
                              columns=["m_kind", "m_keep", "m_cls", "m_t_export", "m_a", "m_b", "m_src_file"]).to_pandas()
            f = f[(f["m_kind"] == "final") & f["m_keep"] & (f["m_cls"] != "excluded_file") & f["m_src_file"].isin(fx)]
            b = np.ceil(f["m_t_export"].to_numpy(float) / 60.0).astype(np.int64)
            m = windows_touching(w["m_host"].to_numpy(), w["m_end"].to_numpy(), float(cfg["W"]),
                                 np.r_[f["m_a"].to_numpy(), f["m_b"].to_numpy()], np.r_[b, b])
        drop[g.index] = m[rows]
    return drop


def instance_metrics(score, cls, thr):
    from sklearn.metrics import average_precision_score, roc_auc_score
    m = np.isin(cls, ["attack", "benign"]) & np.isfinite(score)
    y, s = (cls[m] == "attack").astype(int), score[m]
    out = dict(n_pos=int(y.sum()), n_neg=int((1 - y).sum()))
    if 0 < y.sum() < len(y):
        out.update(pr_auc=float(average_precision_score(y, s)), roc_auc=float(roc_auc_score(y, s)))
    out["recall"] = {b: float(((s >= t) & (y == 1)).sum() / max(1, y.sum())) for b, t in thr.items()}
    return out


def test_hours(sc):
    """Test gözlem süresi (saat) = gün başına örnek bulunan farklı dakika sayısı / 60 (K59).
    Eski hesap (gün başına max − min) tek tük aykırı zaman damgalı akışlara duyarlıydı (2018 Cuma akışlarında bir gün
    önceye düşen kayıtlar süreyi ~24 sa şişiriyordu -> yanlış alarm/saat olduğundan düşük)."""
    return float(sum(np.unique(np.floor(g.to_numpy(float) / 60.0)).size for _, g in sc.groupby("day")["t"]) / 60.0)


def day_bounds(sc, q=0.001):
    """Şans kontrolü için gün sınırları: %0,1–%99,9 yüzdelikleri (aykırı zaman damgalarına dayanıklı, K59)."""
    return {d: (float(g.quantile(q)), float(g.quantile(1 - q))) for d, g in sc.groupby("day")["t"]}


def ep_metrics(tt):
    ttd, det = tt["ttd"].to_numpy(), tt["detected"].to_numpy().astype(bool)
    if not len(det):
        return dict(det_rate=None, rmst_15=None, rmst_60=None, within={})
    return dict(det_rate=float(det.mean()), rmst_15=rmst(ttd, det, 900), rmst_60=rmst(ttd, det, 3600),
                within={str(h): detection_rate_within(ttd, det, h) for h in HORIZONS})


def nodelay_times(sc, cfg):
    """Dışa verme gecikmesi ablasyonu (plan §3, K35): akış örneğinin alarm anı = son paket (m_t_last). Öznitelikler
    gecikmeden bağımsız olduğu için yeniden eğitim gerekmez (yalnız akış bağlamı)."""
    d = DSDIR[cfg["ds"]]
    t = sc["t"].to_numpy(float).copy()
    for day, g in sc.groupby("day"):
        f = pq.read_table(ROOT / f"features/flow/{d}/{cfg['sensor']}/{day}.parquet", columns=["m_t_last"]).to_pandas()
        t[g.index] = f["m_t_last"].to_numpy(float)[g["row"].to_numpy()]
    return t


def evaluate(run_dir, arms, n_chance=200, thr_file=None, out="eval", delta=900, nodelay=False):
    cfg = json.loads((run_dir / "config.json").read_text())
    rep = json.loads((run_dir / "report.json").read_text())
    if thr_file is None and (run_dir / "recal.json").exists():
        thr_file = "recal.json"  # K72: yeniden kalibre edilmiş eşik varsa varsayılan odur
    if thr_file:  # K55/K72: düzeltilmiş doğrulama süresiyle yeniden kalibre edilmiş eşikler (recalibrate.py)
        rep["thresholds"] = json.loads((run_dir / thr_file).read_text())["thresholds"]
    sc = pd.read_parquet(run_dir / "scores_test.parquet").reset_index(drop=True)
    if nodelay:
        if cfg["context"] != "flow":
            raise ValueError("--nodelay yalnız akış bağlamında (pencere için öznitelikler yeniden üretilmeli)")
        sc["t"] = nodelay_times(sc, cfg)
    sc = sc[np.isfinite(sc["score"])].reset_index(drop=True)
    eps = episodes_with_hosts(cfg["ds"], TEST_DAYS[(cfg["ds"], cfg["fold"])], delta=delta)
    # K17r: "attempted = saldırı" kolunda epizodlar attempted akışlar dahil yeniden tanımlanır (ilk denemede başlar)
    eps_att = episodes_with_hosts(cfg["ds"], TEST_DAYS[(cfg["ds"], cfg["fold"])], attempted=True) \
        if "att_attack" in arms and (ROOT / f"labels/episodes/episodes_{cfg['ds']}_d900_att.parquet").exists() else None
    hours = test_hours(sc)
    res = dict(run_id=rep["run_id"], ds=cfg["ds"], fold=cfg["fold"], sensor=cfg["sensor"], context=cfg["context"], det=cfg["det"],
               seed=cfg["seed"], W=cfg.get("W"), test_hours=hours, n_episodes=int(len(eps)), arms={})
    ttd_rows = []
    bounds = day_bounds(sc)
    res["chance"] = {b: chance_detection(alarm_hits(sc, thr), eps, bounds, horizons=(900, 3600), n=n_chance, seed=cfg["seed"])
                     for b, thr in rep["thresholds"].items()} if len(eps) and n_chance > 0 else {}
    eps_main = eps
    for arm in arms:
        eps = eps_att if (arm == "att_attack" and eps_att is not None) else eps_main
        res.setdefault("episodes_by_arm", {})[arm] = int(len(eps))
        s2 = sc.copy()
        h_arm = hours
        if arm in DROP_ARMS:  # duyarlılık 3 / 8: örnekler tamamen dışlanır, FA paydası kalan gözlem süresi
            dm = drop_mask(sc, cfg, arm)
            res.setdefault("dropped_share", {})[arm] = float(dm.mean())
            s2 = s2[~dm]
            h_arm = test_hours(s2)
            s2["cls"] = arm_classes(sc, cfg, "main")[~dm]
        else:
            s2["cls"] = arm_classes(sc, cfg, arm)
        ra = dict(instance=instance_metrics(s2["score"].to_numpy(), s2["cls"].to_numpy(), rep["thresholds"]), budgets={})
        for b, thr in rep["thresholds"].items():
            ev = alarm_events(s2, thr, cfg["refractory"])
            kinds = classify_events(ev, eps) if len(ev) else pd.Series(dtype=object)
            hits = alarm_hits(s2, thr)
            variants = {"first": ttd_table(eps, hits),                 # ana: ilk eşik aşımı (K43), temas aralığı (K46)
                        "oper": ttd_table(eps, ev),                    # operasyonel: bekleme sonrası ilk alarm olayı
                        "wide": ttd_table(eps, hits, mode="wide")}     # duyarlılık: geniş host kümesi
            ra["budgets"][b] = dict(events=int(len(ev)), true=int((kinds == "true").sum()), ignore=int((kinds == "ignore").sum()),
                                    false=int((kinds == "false").sum()), fa_per_hour=float((kinds == "false").sum() / h_arm),
                                    **ep_metrics(variants["first"]),
                                    variants={k: ep_metrics(v) for k, v in variants.items() if k != "first"})
            for k, v in variants.items():
                ttd_rows.append(v.assign(arm=arm, budget=b, variant=k))
        res["arms"][arm] = ra
    od = ROOT / "results" / out
    od.mkdir(parents=True, exist_ok=True)
    (od / f"{rep['run_id']}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    if ttd_rows:
        E_all = pd.concat([x for x in (eps_main, eps_att) if x is not None]).drop_duplicates("ep_id")
        T = pd.concat(ttd_rows, ignore_index=True).merge(E_all[["ep_id", "group", "subject", "day", "n_hosts"]], on="ep_id", how="left")
        T.to_parquet(od / f"ttd_{rep['run_id']}.parquet", index=False)
    return res


def summary_rows(r):
    rows = []
    for arm, ra in r["arms"].items():
        for b, m in ra["budgets"].items():
            rows.append(dict(run_id=r["run_id"], ds=r["ds"], fold=r["fold"], sensor=r["sensor"], context=r["context"],
                             det=r["det"], seed=r["seed"], arm=arm, budget=float(b), det_rate=m["det_rate"],
                             rmst_15=m["rmst_15"], rmst_60=m["rmst_60"], fa_per_hour=m["fa_per_hour"],
                             rmst_60_oper=m["variants"]["oper"]["rmst_60"], rmst_60_wide=m["variants"]["wide"]["rmst_60"],
                             chance_det_rate=r["chance"].get(b, {}).get("det_rate", {}).get("mean"),
                             chance_within_3600_p95=r["chance"].get(b, {}).get("within", {}).get("3600", {}).get("p95"),
                             recall=ra["instance"]["recall"][b], pr_auc=ra["instance"].get("pr_auc"),
                             roc_auc=ra["instance"].get("roc_auc"), n_episodes=r["n_episodes"]))
    return rows


def main():
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern", nargs="?", default="*")
    ap.add_argument("--arms", default="main,noinf,att_benign,att_attack")
    ap.add_argument("--n-chance", type=int, default=200)
    ap.add_argument("--summary", default="summary.csv", help="özet dosya adı (paralel süreçler farklı ad kullanmalı)")
    ap.add_argument("--skip-done", action="store_true", help="eval/<run_id>.json varsa yeniden hesaplama (devam etme)")
    ap.add_argument("--thr-file", default=None, help="koşu dizinindeki eşik dosyası; verilmezse recal.json (varsa), yoksa report.json")
    ap.add_argument("--out", default="eval", help="çıktı dizini (/data/results/<out>)")
    ap.add_argument("--delta", type=int, default=900, help="epizod boşluğu Δ (duyarlılık 5: 300 / 1800)")
    ap.add_argument("--nodelay", action="store_true", help="dışa verme gecikmesi kapalı (yalnız akış koşuları)")
    a = ap.parse_args()
    arms = a.arms.split(",")
    od = ROOT / "results" / a.out
    od.mkdir(parents=True, exist_ok=True)
    runs = [pathlib.Path(p) for p in sorted(glob.glob(str(ROOT / "results/runs" / a.pattern)))]
    runs = [rd for rd in runs if (rd / "scores_test.parquet").exists()]
    rows, n_err = [], 0
    print(f"{len(runs)} koşu (desen {a.pattern})", flush=True)
    for k, rd in enumerate(runs, 1):
        t0 = time.time()
        js = od / f"{rd.name}.json"
        try:
            if a.skip_done and js.exists():
                r = json.loads(js.read_text())
                tag = "ATLA"
            else:
                r = evaluate(rd, arms, a.n_chance, a.thr_file, a.out, a.delta, a.nodelay)
                tag = "OK  "
            rows += summary_rows(r)
            print(f"{tag} [{k}/{len(runs)}] {rd.name} ({time.time() - t0:.0f} sn)", flush=True)
        except Exception as e:  # noqa: BLE001 — bir koşunun hatası diğerlerini durdurmasın
            n_err += 1
            print(f"HATA [{k}/{len(runs)}] {rd.name}: {e!r}", flush=True)
    if rows:
        pd.DataFrame(rows).to_csv(od / a.summary, index=False)
    print(f"BİTTİ: {len(runs) - n_err}/{len(runs)} -> {od / a.summary}", flush=True)
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
