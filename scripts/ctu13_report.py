#!/usr/bin/env python3
"""K69 CTU-13 pilotu (KEŞİFSEL): koşu başına ve yapılandırma başına özet.

Kaynaklar: evaluate_runs (--out eval_ctu13; kalibre eşik, dairesel şans), explore_runs (--out explore_ctu13; host
permütasyonu, kâhin eşit FA) ve skorlar. Ek olarak yanlış alarmlar host türüne göre ayrılır (arka plan etiketsiz olduğu için
"bütün bot dışı host'lar" FA'sı bir ÜST SINIRDIR):
  normal      : README'de doğrulanmış normal host'lar (147.32.84.170, .134, .164)
  normal_weak : güvenilirliği düşük normal sunucular
  bot_pre     : enfeksiyondan önceki bot VM'leri (temiz dönem; test kesiminden enfeksiyon anına kadar)
  background  : geri kalan iç host'lar (etiketsiz)
host-saat = test penceresi sayısı / 60 (pencere adımı 60 sn). Bot başına TTD (kalibre B = 5) ayrıca yazılır.
Kullanım: .venv/bin/python -I scripts/ctu13_report.py s09 [--budget 5] [--eval eval_ctu13] [--explore explore_ctu13] [--suffix _k65hrel__hrel]
  --suffix: koşu adı son eki (varsayılan "": etiketsiz pilot koşuları; B11: _k65hrel ham, _k65hrel__hrel host-göreli)
Çıktı: /data/results/ctu13/<gün><son ek>_runs.csv, _config.csv, _ttd_bot.csv, _fa_hosts.csv
"""
import argparse
import glob
import json
import os
import pathlib
import re
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from yltez.evaluate import alarm_events, alarm_hits, classify_events, ttd_table  # noqa: E402
from yltez.episodes_hosts import episodes_with_hosts  # noqa: E402


def g(d, *ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def host_kind(h, t, meta):
    if h in meta["normal"]:
        return "normal"
    if h in meta["normal_weak"]:
        return "normal_weak"
    ti = meta["infections_utc"].get(h)
    if ti is not None:
        return "bot_pre" if t < ti else "bot_post"
    return "background"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("day")
    ap.add_argument("--budget", type=float, default=5.0)
    ap.add_argument("--eval", default="eval_ctu13")
    ap.add_argument("--explore", default="explore_ctu13")
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    meta = json.loads((ROOT / f"labels/ctu13/{a.day}_meta.json").read_text())
    bk = str(float(a.budget))
    eps = episodes_with_hosts("ctu13", [a.day])
    runs = [pathlib.Path(p) for p in sorted(glob.glob(str(ROOT / f"results/runs/ctu13_{a.day}_*")))]
    pat = re.compile(rf"^ctu13_{re.escape(a.day)}_zeek_W300_.+_s\d+{re.escape(a.suffix)}$")
    runs = [r for r in runs if (r / "scores_test.parquet").exists() and pat.match(r.name)]
    rows, ttd_rows, fa_rows = [], [], []
    for rd in runs:
        cfg = json.loads((rd / "config.json").read_text())
        rep = json.loads((rd / "report.json").read_text())
        ev_js = ROOT / f"results/{a.eval}/{rd.name}.json"
        ex_js = ROOT / f"results/{a.explore}/{rd.name}.json"
        miss = [str(x) for x in (ev_js, ex_js) if not x.exists()]
        if miss:  # K76: eksik değerlendirmeyle rapor üretilmez
            raise SystemExit(f"HATA: {rd.name} için değerlendirme dosyası yok: {miss}")
        E = json.loads(ev_js.read_text())
        X = json.loads(ex_js.read_text())
        sc = pd.read_parquet(rd / "scores_test.parquet")
        sc = sc[np.isfinite(sc["score"])].reset_index(drop=True)
        thr = float(rep["thresholds"][bk])
        ev = alarm_events(sc, thr, float(cfg.get("refractory", 300.0)))
        kinds = classify_events(ev, eps).to_numpy() if len(ev) else np.array([], dtype=object)
        f = ev[kinds == "false"]
        fk = np.array([host_kind(h, t, meta) for h, t in zip(f["host"], f["t"])], dtype=object)
        # host-saat (pencere bağlamı: test penceresi sayısı / 60; akış bağlamı: host başına farklı dakika / 60)
        lh = pd.concat([sc[["h1", "t"]].rename(columns={"h1": "host"}),
                        sc.loc[sc["h2"].notna(), ["h2", "t"]].rename(columns={"h2": "host"})], ignore_index=True)
        lh = lh[lh["host"].notna()]
        lh = lh.assign(m=np.floor(lh["t"].to_numpy(float) / 60.0)).drop_duplicates(["host", "m"])
        hk = np.array([host_kind(h, t, meta) for h, t in zip(lh["host"], lh["t"])], dtype=object)
        hh = pd.Series(1.0 / 60.0, index=range(len(hk))).groupby(hk).sum().to_dict()
        fa_cnt = pd.Series(fk).value_counts().to_dict()
        b = g(E, "arms", "main", "budgets", bk) or {}
        tt = ttd_table(eps, alarm_hits(sc, thr)).merge(eps[["ep_id", "subject"]], on="ep_id")
        for r in tt.itertuples():
            ttd_rows.append(dict(run_id=rd.name, det=cfg["det"], seed=cfg["seed"], bot=r.subject, detected=bool(r.detected),
                                 ttd_min=float(r.ttd) / 60 if r.detected else None))
        for h, n in f["host"].value_counts().head(10).items():
            fa_rows.append(dict(run_id=rd.name, det=cfg["det"], seed=cfg["seed"], host=h, kind=host_kind(h, f.loc[f["host"] == h, "t"].iloc[0], meta),
                                false_events=int(n)))
        rows.append(dict(
            run_id=rd.name, sensor=cfg["sensor"], context=cfg["context"], det=cfg["det"], seed=cfg["seed"],
            val_hours=rep.get("val_hours"), test_hours=E.get("test_hours"), n_hosts=X.get("n_hosts"), n_episodes=len(eps),
            thr=thr, det_rate=b.get("det_rate"), rmst60_min=(b["rmst_60"] / 60 if b.get("rmst_60") is not None else None),
            within15=g(b, "within", "900"), fa_h=b.get("fa_per_hour"),
            chance_det=g(E, "chance", bk, "det_rate", "mean"),
            perm_det=g(X, "perm_cal", "perm_det_mean"), p_det=g(X, "perm_cal", "p_det"), p_rmst=g(X, "perm_cal", "p_rmst"),
            orc_det=g(X, "oracle", "det_rate"), orc_rmst60_min=g(X, "oracle", "rmst60_min"), orc_fa_h=g(X, "oracle", "fa_per_hour"),
            orc_p_det=g(X, "perm_oracle", "p_det"), orc_p_rmst=g(X, "perm_oracle", "p_rmst"),
            pr_auc=g(E, "arms", "main", "instance", "pr_auc"), roc_auc=g(E, "arms", "main", "instance", "roc_auc"),
            fa_normal=int(fa_cnt.get("normal", 0)), fa_normal_weak=int(fa_cnt.get("normal_weak", 0)),
            fa_bot_pre=int(fa_cnt.get("bot_pre", 0)), fa_background=int(fa_cnt.get("background", 0)),
            hh_normal=hh.get("normal", 0.0), hh_background=hh.get("background", 0.0),
            fa_per_hh_normal=(fa_cnt.get("normal", 0) / hh["normal"]) if hh.get("normal") else None,
            fa_per_hh_background=(fa_cnt.get("background", 0) / hh["background"]) if hh.get("background") else None))
    if not rows:
        print("koşu yok")
        return 1
    R = pd.DataFrame(rows)
    od = ROOT / "results/ctu13"
    od.mkdir(parents=True, exist_ok=True)
    tag = f"{a.day}{a.suffix}"
    R.to_csv(od / f"{tag}_runs.csv", index=False)
    pd.DataFrame(ttd_rows).to_csv(od / f"{tag}_ttd_bot.csv", index=False)
    pd.DataFrame(fa_rows).to_csv(od / f"{tag}_fa_hosts.csv", index=False)
    mean_cols = ["det_rate", "rmst60_min", "within15", "fa_h", "chance_det", "perm_det", "orc_det", "orc_rmst60_min", "orc_fa_h",
                 "pr_auc", "fa_normal", "fa_bot_pre", "fa_background", "fa_per_hh_normal", "fa_per_hh_background"]
    med_cols = ["p_det", "p_rmst", "orc_p_det", "orc_p_rmst"]
    key = ["sensor", "context", "det"]
    C = R.groupby(key)[mean_cols].mean().join(R.groupby(key)[med_cols].median()).join(R.groupby(key).size().rename("n_seeds"))
    C = C.reset_index()
    C.to_csv(od / f"{tag}_config.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(f"== CTU-13 {a.day}{a.suffix}: {len(eps)} epizod, B = {a.budget}/sa, test {R['test_hours'].iloc[0]} sa, "
          f"doğrulama {R['val_hours'].iloc[0]} sa, host {R['n_hosts'].iloc[0]}")
    print("\n-- kalibre eşik (tohum ortalaması; p: medyan)")
    print(C[key + ["n_seeds", "det_rate", "within15", "rmst60_min", "fa_h", "chance_det", "perm_det", "p_det", "p_rmst",
                   "pr_auc"]].round(3).to_string(index=False))
    print("\n-- kâhin eşik (testte FA = B) + host permütasyonu")
    print(C[key + ["orc_fa_h", "orc_det", "orc_rmst60_min", "orc_p_det", "orc_p_rmst"]].round(3).to_string(index=False))
    print("\n-- yanlış alarm olayları host türüne göre (kalibre; tohum ortalaması) ve host-saat başına")
    print(C[key + ["fa_normal", "fa_bot_pre", "fa_background", "fa_per_hh_normal", "fa_per_hh_background"]].round(4).to_string(index=False))
    T = pd.DataFrame(ttd_rows)
    if len(T):
        P = T.groupby(["det", "bot"])["ttd_min"].median().unstack("bot").round(1)
        print("\n-- bot başına TTD (dk; tohum medyanı; boş = tespit yok)")
        print(P.to_string())
    print(f"\nçıktılar: {od}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
