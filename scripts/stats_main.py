#!/usr/bin/env python3
"""F7 istatistik (ANALYSIS_PLAN §9, K48): birincil testler, betimsel tablolar, kampanya LOCO, ×4 bütçe karşılaştırması.

Girdi: /data/results/eval/summary_*.csv ve ttd_<run_id>.parquet (evaluate_runs.py çıktıları).
Birim: epizod. Yapılandırma = görünüm × bağlam × dedektör; tohumlar epizod başına MEDYAN TTD ile birleştirilir
(tespit edilmeyen = ∞; tohumların çoğunluğunda tespit yoksa epizod tespit edilmemiş). Havuz: 2017 (f17) + 2018 (fold1 Thu +
fold2 Fri) test epizodları. Birincil uç nokta: B=5, etiket kolu "main", TTD türü "first", RMST₆₀ farkı (eşleştirilmiş).
Aileler (Holm ayrı): AS1 Zeek−NFStream (7 test); AS2 = H2a pencere−akış (6 test, derin katman: Botnet + Infiltration)
+ H2b LSTM−DenseAE (pencere, 2 test, bütün epizodlar).
Çıktı: /data/results/stats/{primary_tests,config_table,loco,sens_epochs,chance}.csv + ekrana özet.
Kullanım: .venv/bin/python -I scripts/stats_main.py [--boot 10000] [--budget 5.0] [--arm main]
"""
import argparse
import glob
import os
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
TAU60, TAU15 = 3600.0, 900.0
DEEP = ("Botnet", "Infiltration")
CTX = {"flow": "akış", "window": "pencere"}


def check_complete(S, tag):
    """Eksik koşuyla istatistik yapılmasın (14 Kas'ta 59/64 değerlendirmeyle çalıştırılmıştı)."""
    runs = S.drop_duplicates("run_id")
    n = runs.groupby(["ds", "fold", "sensor", "context", "det"])["seed"].nunique()
    exp = {d: (5 if d in ("if", "ae", "lstm") else 1) for d in ("if", "ecod", "ae", "lstm", "maxz")} if tag == "main" else {}
    bad = [(k, v) for k, v in n.items() if exp and v != exp[k[4]]]
    want = 174 if tag == "main" else None
    if bad or (want and len(runs) != want):
        return f"EKSİK: {len(runs)} koşu (beklenen {want}); tohum sayısı tutmayan yapılandırmalar: {bad[:6]}"
    return None


def load(budget, arm, tag, ttd_dir="eval", prefix="ttd_", allow_incomplete=False, eval_dir="eval"):
    S = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(ROOT / "results" / eval_dir / "summary_*.csv")))], ignore_index=True)
    S = S[S["run_id"].str.endswith(f"_{tag}") & S["fold"].isin(["f17", "fold1", "fold2"])]  # ana katlar (LODO/xcal/g* ayrı)
    msg = check_complete(S, tag)
    if msg and not allow_incomplete:
        raise SystemExit(msg + "  (--allow-incomplete ile geçilebilir)")
    runs = S.drop_duplicates("run_id")[["run_id", "ds", "fold", "sensor", "context", "det", "seed"]]
    T = []
    for r in runs.itertuples():
        t = pd.read_parquet(ROOT / "results" / ttd_dir / f"{prefix}{r.run_id}.parquet")
        t = t[(t["arm"] == arm) & (t["budget"].astype(float) == budget)]
        T.append(t.assign(run_id=r.run_id, ds=r.ds, fold=r.fold, sensor=r.sensor, context=r.context, det=r.det, seed=r.seed))
    T = pd.concat(T, ignore_index=True)
    T["ttd"] = np.where(T["detected"].astype(bool), T["ttd"].astype(float), np.inf)
    T["campaign"] = T["day"].astype(str) + "|" + T["group"].astype(str)
    S = S[(S["arm"] == arm) & (S["budget"] == budget)]
    return S, T


def per_episode(T, variant="first"):
    """(görünüm, bağlam, dedektör, epizod) başına tohum medyanı TTD."""
    t = T[T["variant"] == variant]
    g = t.groupby(["sensor", "context", "det", "ds", "ep_id", "group", "campaign"], as_index=False)["ttd"].median()
    return g


def rmst(x, tau):
    return float(np.mean(np.minimum(x, tau)))


def cliffs_delta(a, b):
    a, b = np.minimum(a, TAU60), np.minimum(b, TAU60)
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    return float((gt - lt) / (len(a) * len(b)))


CLUSTER = "episode"  # K63: "campaign" -> kampanya küme bootstrap'i (aynı kampanyanın epizodları birlikte örneklenir)


def paired(E, A, B, eps_filter=None, boot=10000, seed=0):
    """A, B: (sensor, context, det) üçlüleri. Eşleştirilmiş RMST₆₀ farkı (A − B) + bootstrap GA ve p.
    CLUSTER == "campaign": birim kampanya (ör. 2018 Bot'un 10 kurbanı tek küme); fark = örneklenen epizodların ortalaması."""
    ka = E.set_index(["sensor", "context", "det"]).loc[A].set_index("ep_id")
    kb = E.set_index(["sensor", "context", "det"]).loc[B].set_index("ep_id")
    common = ka.index.intersection(kb.index)
    if eps_filter is not None:
        common = common[ka.loc[common, "group"].isin(eps_filter).to_numpy()]
    a = ka.loc[common, "ttd"].to_numpy(float)
    b = kb.loc[common, "ttd"].to_numpy(float)
    d = np.minimum(a, TAU60) - np.minimum(b, TAU60)
    rng = np.random.default_rng(seed)
    if CLUSTER == "campaign":
        cl = pd.factorize(ka.loc[common, "campaign"].to_numpy())[0]
        sums, cnt = np.bincount(cl, weights=d), np.bincount(cl).astype(float)
        idx = rng.integers(0, len(sums), size=(boot, len(sums)))
        bd = sums[idx].sum(1) / cnt[idx].sum(1)
    else:
        idx = rng.integers(0, len(d), size=(boot, len(d)))
        bd = d[idx].mean(1)
    p = float(min(1.0, 2 * min((bd <= 0).mean(), (bd >= 0).mean())))
    det_a, det_b = np.isfinite(a).mean(), np.isfinite(b).mean()
    return dict(n_ep=int(len(d)), rmst60_A=rmst(a, TAU60) / 60, rmst60_B=rmst(b, TAU60) / 60, diff_min=float(d.mean() / 60),
                ci_lo=float(np.quantile(bd, 0.025) / 60), ci_hi=float(np.quantile(bd, 0.975) / 60), p=p,
                det_A=float(det_a), det_B=float(det_b), cliffs=cliffs_delta(a, b), common=list(common))


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    m = len(ps)
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i]))
        adj[i] = run
    return adj


def tests(E, boot):
    fam = []
    for ctx, dets in (("flow", ("if", "ecod", "ae")), ("window", ("if", "ecod", "ae", "lstm"))):
        for det in dets:
            fam.append(("AS1", f"Zeek − NFStream | {CTX[ctx]} {det}", ("zeek", ctx, det), ("nfstream", ctx, det), None))
    for s in ("zeek", "nfstream"):
        for det in ("if", "ecod", "ae"):
            fam.append(("AS2", f"Pencere − akış | {s} {det} (derin katman)", (s, "window", det), (s, "flow", det), DEEP))
    for s in ("zeek", "nfstream"):
        fam.append(("AS2", f"LSTM − DenseAE | {s} pencere", (s, "window", "lstm"), (s, "window", "ae"), None))
    rows = []
    have = set(map(tuple, E[["sensor", "context", "det"]].drop_duplicates().to_numpy()))
    for i, (f, name, A, B, flt) in enumerate(fam):
        if A not in have or B not in have:  # alt küme analizleri (ör. yalnız akış koşuları)
            continue
        r = paired(E, A, B, flt, boot, seed=1000 + i)
        r.pop("common")
        rows.append(dict(family=f, test=name, **r))
    R = pd.DataFrame(rows)
    if R.empty:
        return R, fam
    R["p_holm"] = np.nan
    for f, g in R.groupby("family"):
        R.loc[g.index, "p_holm"] = holm(g["p"].to_numpy())
    return R, fam


def loco(E, fam, boot):
    rows = []
    camps = sorted(E["campaign"].unique())
    have = set(map(tuple, E[["sensor", "context", "det"]].drop_duplicates().to_numpy()))
    for f, name, A, B, flt in fam:
        if A not in have or B not in have:
            continue
        full = paired(E, A, B, flt, boot=200)
        for c in camps:
            Ec = E[E["campaign"] != c]
            try:
                r = paired(Ec, A, B, flt, boot=200)
            except (KeyError, ValueError, IndexError):
                continue
            if r["n_ep"] == 0:
                continue
            rows.append(dict(family=f, test=name, left_out=c, n_ep=r["n_ep"], diff_min=r["diff_min"],
                             full_diff_min=full["diff_min"], sign_same=np.sign(r["diff_min"]) == np.sign(full["diff_min"])))
    return pd.DataFrame(rows)


def config_table(E, S):
    rows = []
    for (s, c, d), g in E.groupby(["sensor", "context", "det"]):
        for scope, gg in (("havuz", g), ("2017", g[g["ds"] == "cic2017"]), ("2018", g[g["ds"] == "cic2018"])):
            x = gg["ttd"].to_numpy(float)
            if not len(x):
                continue
            ss = S[(S["sensor"] == s) & (S["context"] == c) & (S["det"] == d)]
            if scope != "havuz":
                ss = ss[ss["ds"] == ("cic2017" if scope == "2017" else "cic2018")]
            rows.append(dict(sensor=s, context=c, det=d, scope=scope, n_ep=len(x), det_rate=float(np.isfinite(x).mean()),
                             within_1m=float((x <= 60).mean()), within_5m=float((x <= 300).mean()),
                             within_15m=float((x <= 900).mean()), within_60m=float((x <= 3600).mean()),
                             rmst15_min=rmst(x, TAU15) / 60, rmst60_min=rmst(x, TAU60) / 60,
                             fa_per_hour=float(ss["fa_per_hour"].mean()) if len(ss) else np.nan,
                             chance_det=float(ss["chance_det_rate"].mean()) if len(ss) else np.nan,
                             pr_auc=float(ss["pr_auc"].mean()) if len(ss) else np.nan))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--budget", type=float, default=5.0)
    ap.add_argument("--arm", default="main")
    ap.add_argument("--eval-dir", default="eval", help="özetlerin dizini (K55 sonrası: eval2)")
    ap.add_argument("--ttd-dir", default=None, help="TTD tablolarının dizini (varsayılan: --eval-dir)")
    ap.add_argument("--out", default="stats", help="çıktı dizini (/data/results/<out>)")
    ap.add_argument("--ttd-prefix", default="ttd_")
    ap.add_argument("--variant", default="first", help="first (ana) | oracle (keşifsel: --ttd-dir explore --ttd-prefix ttdx_)")
    ap.add_argument("--suffix", default="", help="çıktı dosya son eki (ör. _oracle)")
    ap.add_argument("--allow-incomplete", action="store_true")
    ap.add_argument("--cluster", default="episode", choices=["episode", "campaign"],
                    help="bootstrap birimi (K63 duyarlılığı: campaign = kampanya küme bootstrap'i)")
    a = ap.parse_args()
    global CLUSTER
    CLUSTER = a.cluster
    if CLUSTER != "episode":
        print(f"*** Bootstrap birimi: {CLUSTER} (K63 duyarlılığı) ***")
    od = ROOT / "results" / a.out
    od.mkdir(parents=True, exist_ok=True)
    main_analysis = a.variant == "first"
    a.ttd_dir = a.ttd_dir or a.eval_dir
    S, T = load(a.budget, a.arm, "main", a.ttd_dir, a.ttd_prefix, a.allow_incomplete, a.eval_dir)
    if not main_analysis:
        print(f"*** KEŞİFSEL analiz (variant={a.variant}); ana sonuç DEĞİL ***")
        S = S.assign(fa_per_hour=np.nan, chance_det_rate=np.nan)
    E = per_episode(T, a.variant)
    n_ep = E.groupby("ds")["ep_id"].nunique().to_dict()
    print(f"Epizod: {n_ep}; kampanya: {E['campaign'].nunique()}; yapılandırma: {E.groupby(['sensor','context','det']).ngroups}")
    R, fam = tests(E, a.boot)
    if R.empty:
        R = pd.DataFrame(columns=["family", "test", "n_ep", "rmst60_A", "rmst60_B", "diff_min", "ci_lo", "ci_hi", "p", "p_holm",
                                  "det_A", "det_B", "cliffs"])
    R.to_csv(od / f"primary_tests{a.suffix}.csv", index=False)
    C = config_table(E, S)
    C.to_csv(od / f"config_table{a.suffix}.csv", index=False)
    L = loco(E, fam, a.boot)
    L.to_csv(od / f"loco{a.suffix}.csv", index=False)
    # tür karşılaştırması (oper / wide) — betimsel
    V = None if not main_analysis else pd.concat([per_episode(T, v).assign(variant=v) for v in ("first", "oper", "wide")])
    if V is not None:
      V.groupby(["variant", "sensor", "context", "det"])["ttd"].agg(
        det_rate=lambda x: float(np.isfinite(x).mean()), rmst60_min=lambda x: rmst(x.to_numpy(float), TAU60) / 60
      ).reset_index().to_csv(od / f"variants{a.suffix}.csv", index=False)
    # ×4 bütçe (tohum 11): aynı yapılandırma, ana kol tohum 11 ile
    try:
        if not main_analysis:
            raise FileNotFoundError("keşifsel kipte ×4 bütçe karşılaştırması yapılmaz")
        S2, T2 = load(a.budget, a.arm, "ep200", a.ttd_dir, a.ttd_prefix, True, a.eval_dir)
        e2 = per_episode(T2)
        e1 = per_episode(T[T["seed"] == 11])
        m = e1.merge(e2, on=["sensor", "context", "det", "ds", "ep_id", "group", "campaign"], suffixes=("_ep50", "_ep200"))
        SE = m.groupby(["sensor", "context", "det", "ds"]).apply(lambda g: pd.Series(dict(
            n_ep=len(g), det_ep50=float(np.isfinite(g["ttd_ep50"]).mean()), det_ep200=float(np.isfinite(g["ttd_ep200"]).mean()),
            rmst60_ep50=rmst(g["ttd_ep50"].to_numpy(float), TAU60) / 60, rmst60_ep200=rmst(g["ttd_ep200"].to_numpy(float), TAU60) / 60)),
            include_groups=False).reset_index()
        SE.to_csv(od / f"sens_epochs{a.suffix}.csv", index=False)
    except (ValueError, FileNotFoundError, KeyError) as e:
        SE = None
        print(f"×4 bütçe karşılaştırması yapılamadı: {e!r}")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print("\n== Birincil testler (B=%.0f, kol %s; fark = A − B, dk; negatif = A daha hızlı) ==" % (a.budget, a.arm))
    print(R[["family", "test", "n_ep", "rmst60_A", "rmst60_B", "diff_min", "ci_lo", "ci_hi", "p", "p_holm", "det_A", "det_B", "cliffs"]]
          .round(3).to_string(index=False))
    print("\n== Yapılandırma tablosu (havuz) ==")
    print(C[C["scope"] == "havuz"].drop(columns=["scope"]).round(3).to_string(index=False))
    print("\n== LOCO: işaret değişen testler ==")
    print(L[~L["sign_same"]][["family", "test", "left_out", "diff_min", "full_diff_min"]].round(2).to_string(index=False) if len(L) and (~L["sign_same"]).any() else "yok")
    if SE is not None:
        print("\n== ×4 eğitim bütçesi (tohum 11) ==")
        print(SE.round(3).to_string(index=False))
    print(f"\nDosyalar: {od}")


if __name__ == "__main__":
    main()
