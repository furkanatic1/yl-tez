#!/usr/bin/env python3
"""K65 A4–A6 (KEŞİFSEL; sonuçlar görüldükten sonra, sapma kaydı 2026-12-12): birincil testlerin tamamlayıcı istatistikleri.

Birincil testler, aileler, epizod birimi ve tohum birleştirme stats_main.py ile AYNIDIR (plan §9); bu betik yalnız ek
özetler üretir, birincil sonucu değiştirmez.
  A4  Eşleştirilmiş etki büyüklüğü ve alternatif p değerleri (her test, τ = 60 dk):
        rank_biserial : eşleştirilmiş sıra-iki serili korelasyon (Kerby); fark = A − B, pozitif = A daha GEÇ
        n_A_erken / n_B_erken / n_esit : epizod sayıları
        p_signflip    : epizod düzeyinde işaret çevirme permütasyon testi (ortalama fark; iki yönlü), Holm aile içinde
        p_signflip_kampanya : aynı test, işaretler kampanya düzeyinde çevrilir (kampanya bağımlılığı)
        p_wilcoxon    : Wilcoxon işaretli sıra testi (sıfır farklar dışlanır; scipy varsa)
  A6  τ duyarlılığı: τ ∈ {15, 30, 60, 120} dk için eşleştirilmiş RMST_τ farkı + epizod bootstrap %95 GA (2000)
      ve yapılandırma başına RMST_τ (havuz / 2017 / 2018).
  A5  Tohum değişkenliği: (a) yapılandırma × kapsam için tohum başına tespit oranı, RMST₆₀, RMST₁₅ ve FA/saat'in
      min / medyan / maks değeri; (b) her birincil test için aynı tohumlu koşu çiftlerinde RMST₆₀ farkının dağılımı.
Kullanım:
  .venv/bin/python -u -I scripts/k65_stats_extra.py --eval-dir eval3 --out k65
  .venv/bin/python -u -I scripts/k65_stats_extra.py --eval-dir eval3 --ttd-dir explore3 --ttd-prefix ttdx_ --variant oracle \
      --out k65 --suffix _oracle      (kâhin eşik, keşifsel)
Çıktı: /data/results/<out>/{extra_tests,tau_tests,tau_config,seed_tests,seed_spread}<suffix>.csv
"""
import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import stats_main as sm  # noqa: E402  (ROOT, load, per_episode, rmst, holm, CTX, DEEP)

TAUS = (900.0, 1800.0, 3600.0, 7200.0)


def families():
    """stats_main.tests ile aynı aileler ve sıra."""
    fam = []
    for ctx, dets in (("flow", ("if", "ecod", "ae")), ("window", ("if", "ecod", "ae", "lstm"))):
        for det in dets:
            fam.append(("AS1", f"Zeek − NFStream | {sm.CTX[ctx]} {det}", ("zeek", ctx, det), ("nfstream", ctx, det), None))
    for s in ("zeek", "nfstream"):
        for det in ("if", "ecod", "ae"):
            fam.append(("AS2", f"Pencere − akış | {s} {det} (derin katman)", (s, "window", det), (s, "flow", det), sm.DEEP))
    for s in ("zeek", "nfstream"):
        fam.append(("AS2", f"LSTM − DenseAE | {s} pencere", (s, "window", "lstm"), (s, "window", "ae"), None))
    return fam


def pair(E, A, B, flt):
    """stats_main.paired ile aynı eşleştirme: ortak epizodlar, isteğe bağlı aile (derin katman) süzgeci."""
    ka = E.set_index(["sensor", "context", "det"]).loc[A].set_index("ep_id")
    kb = E.set_index(["sensor", "context", "det"]).loc[B].set_index("ep_id")
    common = ka.index.intersection(kb.index)
    if flt is not None:
        common = common[ka.loc[common, "group"].isin(flt).to_numpy()]
    return (ka.loc[common, "ttd"].to_numpy(float), kb.loc[common, "ttd"].to_numpy(float),
            ka.loc[common, "campaign"].to_numpy())


def rank_biserial(d):
    nz = d[d != 0]
    if not len(nz):
        return 0.0
    r = pd.Series(np.abs(nz)).rank(method="average").to_numpy()
    return float((r[nz > 0].sum() - r[nz < 0].sum()) / r.sum())


def signflip_p(d, rng, n=20000):
    if not len(d) or np.all(d == 0):
        return 1.0
    obs = abs(d.mean())
    s = rng.choice(np.array([-1.0, 1.0]), size=(n, len(d)))
    st = np.abs((s * d).mean(1))
    return float((1 + (st >= obs - 1e-9).sum()) / (1 + n))


def signflip_cluster_p(d, cl, rng, n=20000):
    if not len(d) or np.all(d == 0):
        return 1.0
    codes = pd.factorize(cl)[0]
    D = np.bincount(codes, weights=d)
    N = len(d)
    obs = abs(D.sum()) / N
    s = rng.choice(np.array([-1.0, 1.0]), size=(n, len(D)))
    st = np.abs((s * D).sum(1)) / N
    return float((1 + (st >= obs - 1e-9).sum()) / (1 + n))


def wilcoxon_p(d):
    nz = d[d != 0]
    if len(nz) < 2:
        return np.nan
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(nz).pvalue)
    except Exception:  # noqa: BLE001 — scipy yoksa ya da uygun değilse
        return np.nan


def boot_ci(d, rng, n=2000):
    if not len(d):
        return np.nan, np.nan
    idx = rng.integers(0, len(d), size=(n, len(d)))
    bd = d[idx].mean(1)
    return float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))


def extra_tests(E):
    rows, tau_rows = [], []
    for i, (f, name, A, B, flt) in enumerate(families()):
        try:
            a, b, cl = pair(E, A, B, flt)
        except KeyError:
            continue  # alt küme analizinde yapılandırma yok
        rng = np.random.default_rng(5000 + i)
        d = np.minimum(a, sm.TAU60) - np.minimum(b, sm.TAU60)
        rows.append(dict(family=f, test=name, n_ep=len(d), diff_min=float(d.mean() / 60) if len(d) else np.nan,
                         rank_biserial=rank_biserial(d), n_A_erken=int((d < 0).sum()), n_B_erken=int((d > 0).sum()),
                         n_esit=int((d == 0).sum()), n_kampanya=int(len(set(cl))),
                         p_signflip=signflip_p(d, rng), p_signflip_kampanya=signflip_cluster_p(d, cl, rng), p_wilcoxon=wilcoxon_p(d)))
        for tau in TAUS:
            dt = np.minimum(a, tau) - np.minimum(b, tau)
            lo, hi = boot_ci(dt, rng)
            tau_rows.append(dict(family=f, test=name, tau_min=int(tau / 60), n_ep=len(dt), diff_min=float(dt.mean() / 60),
                                 ci_lo=lo / 60, ci_hi=hi / 60, p_signflip=signflip_p(dt, rng, 10000)))
    R = pd.DataFrame(rows)
    if len(R):
        R["p_signflip_holm"] = np.nan
        R["p_signflip_kampanya_holm"] = np.nan
        for _, g in R.groupby("family"):
            R.loc[g.index, "p_signflip_holm"] = sm.holm(g["p_signflip"].to_numpy())
            R.loc[g.index, "p_signflip_kampanya_holm"] = sm.holm(g["p_signflip_kampanya"].to_numpy())
    TT = pd.DataFrame(tau_rows)
    if len(TT):
        TT["p_signflip_holm"] = np.nan
        for _, g in TT.groupby(["family", "tau_min"]):
            TT.loc[g.index, "p_signflip_holm"] = sm.holm(g["p_signflip"].to_numpy())
    return R, TT


def tau_config(E):
    rows = []
    for (s, c, d), g in E.groupby(["sensor", "context", "det"]):
        for scope, gg in (("havuz", g), ("2017", g[g["ds"] == "cic2017"]), ("2018", g[g["ds"] == "cic2018"])):
            x = gg["ttd"].to_numpy(float)
            if len(x):
                rows.append(dict(sensor=s, context=c, det=d, scope=scope, n_ep=len(x),
                                 **{f"rmst{int(t / 60)}_min": sm.rmst(x, t) / 60 for t in TAUS}))
    return pd.DataFrame(rows)


def seed_tests(T, variant):
    """Her birincil test için aynı tohumlu koşu çiftleri (tohum birleştirmesi olmadan) — RMST₆₀ farkının dağılımı."""
    t = T[T["variant"] == variant]
    rows = []
    for f, name, A, B, flt in families():
        ta = t[(t["sensor"] == A[0]) & (t["context"] == A[1]) & (t["det"] == A[2])]
        tb = t[(t["sensor"] == B[0]) & (t["context"] == B[1]) & (t["det"] == B[2])]
        seeds = sorted(set(ta["seed"]) & set(tb["seed"]))
        diffs = []
        for s in seeds:
            xa = ta[ta["seed"] == s].groupby("ep_id").agg(ttd=("ttd", "first"), group=("group", "first"))
            xb = tb[tb["seed"] == s].groupby("ep_id")["ttd"].first()
            common = xa.index.intersection(xb.index)
            if flt is not None:
                common = common[xa.loc[common, "group"].isin(flt).to_numpy()]
            if not len(common):
                continue
            d = np.minimum(xa.loc[common, "ttd"].to_numpy(float), sm.TAU60) - np.minimum(xb.loc[common].to_numpy(float), sm.TAU60)
            diffs.append(d.mean() / 60)
        if diffs:
            dd = np.array(diffs)
            rows.append(dict(family=f, test=name, n_tohum=len(dd), diff_min=float(np.min(dd)), diff_med=float(np.median(dd)),
                             diff_max=float(np.max(dd)), ayni_isaret=int((np.sign(dd) == np.sign(np.median(dd))).sum())))
    return pd.DataFrame(rows)


def seed_spread(T, S):
    t = T[T["variant"] == "first"]
    rows = []
    for (s, c, d), g in t.groupby(["sensor", "context", "det"]):
        for scope, ds in (("havuz", None), ("2017", "cic2017"), ("2018", "cic2018")):
            gg = g if ds is None else g[g["ds"] == ds]
            if gg.empty:
                continue
            ss = S[(S["sensor"] == s) & (S["context"] == c) & (S["det"] == d)]
            if ds is not None:
                ss = ss[ss["ds"] == ds]
            per = []
            for seed, x in gg.groupby("seed"):
                v = x["ttd"].to_numpy(float)
                fa = ss.loc[ss["seed"] == seed, "fa_per_hour"]
                per.append((float(np.isfinite(v).mean()), sm.rmst(v, sm.TAU60) / 60, sm.rmst(v, sm.TAU15) / 60,
                            float(fa.mean()) if len(fa) else np.nan))
            P = np.array(per, dtype=float)
            row = dict(sensor=s, context=c, det=d, scope=scope, n_tohum=len(P))
            for j, k in enumerate(("det", "rmst60", "rmst15", "fa")):
                col = P[:, j]
                row.update({f"{k}_min": np.nanmin(col), f"{k}_med": np.nanmedian(col), f"{k}_max": np.nanmax(col)})
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default="eval3")
    ap.add_argument("--ttd-dir", default=None)
    ap.add_argument("--ttd-prefix", default="ttd_")
    ap.add_argument("--variant", default="first", help="first (ana TTD) | oracle (kâhin; --ttd-dir explore3 --ttd-prefix ttdx_)")
    ap.add_argument("--budget", type=float, default=5.0)
    ap.add_argument("--arm", default="main")
    ap.add_argument("--out", default="k65")
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    od = sm.ROOT / "results" / a.out
    od.mkdir(parents=True, exist_ok=True)
    S, T = sm.load(a.budget, a.arm, "main", a.ttd_dir or a.eval_dir, a.ttd_prefix, False, a.eval_dir)
    E = sm.per_episode(T, a.variant)
    print(f"*** KEŞİFSEL (K65 A4–A6), variant={a.variant} *** epizod: {E.groupby('ds')['ep_id'].nunique().to_dict()}; "
          f"yapılandırma: {E.groupby(['sensor', 'context', 'det']).ngroups}", flush=True)
    R, TT = extra_tests(E)
    C = tau_config(E)
    ST = seed_tests(T, a.variant)
    R.to_csv(od / f"extra_tests{a.suffix}.csv", index=False)
    TT.to_csv(od / f"tau_tests{a.suffix}.csv", index=False)
    C.to_csv(od / f"tau_config{a.suffix}.csv", index=False)
    ST.to_csv(od / f"seed_tests{a.suffix}.csv", index=False)
    pd.set_option("display.width", 230)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 300)
    print("\n== A4: eşleştirilmiş etki büyüklüğü ve alternatif p (τ = 60 dk; fark = A − B, pozitif = A geç) ==")
    print(R.round(3).to_string(index=False))
    print("\n== A6: τ duyarlılığı — eşleştirilmiş RMST_τ farkı (dk), epizod bootstrap %95 GA, işaret çevirme p (Holm) ==")
    print(TT.round(3).to_string(index=False))
    print("\n== A6: yapılandırma başına RMST_τ (dk) ==")
    print(C.round(2).to_string(index=False))
    print("\n== A5b: aynı tohumlu koşu çiftlerinde RMST₆₀ farkı (dk) ==")
    print(ST.round(2).to_string(index=False))
    if a.variant == "first":
        SP = seed_spread(T, S)
        SP.to_csv(od / f"seed_spread{a.suffix}.csv", index=False)
        print("\n== A5a: tohum değişkenliği (min / medyan / maks; deterministik dedektörlerde tek değer) ==")
        print(SP.round(3).to_string(index=False))
    print(f"\nDosyalar: {od}")


if __name__ == "__main__":
    main()
