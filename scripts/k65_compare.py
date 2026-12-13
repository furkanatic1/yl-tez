#!/usr/bin/env python3
"""K65 Faz 2 karşılaştırmaları (KEŞİFSEL, betimsel; Holm yalnız B9 sensör testlerinde; sapma kaydı 2026-12-12).

Birim epizod; tohum medyanı TTD (tespit edilmeyen = ∞); RMST₆₀; FA/saat tohum ortalaması; eşleştirilmiş fark = varyant −
referans (dk), epizod bootstrap %95 GA (10.000). Referans: ana koşular (eval3, *_main; eşikler recal.json/K55, test süresi K59).
Yeni koşuların eşikleri report.json (K55 sonrası kod).
  B10 rule : kural tabanlı referanslar — yapılandırma tablosu; 2017 şans (dairesel), 2018 Cuma host permütasyonu
  B6  thin : C2 inceltme — 2018 Cuma 10 bot; varyant başına tespit, RMST₆₀, FA, host permütasyonu; k0 ↔ ana denkliği
  B9  cf   : ortak öznitelik — ana ile eşleştirilmiş fark; ortak öznitelikte Zeek − NFStream (pencere IF/ECOD/AE; Holm)
  B7  nx   : kirli eğitim — 2018 (11 epizod) ana ile eşleştirilmiş fark; 2018 Cuma host permütasyonu
  B8  seq  : sekans girdili Dense AE — aeseq(L) ↔ Dense AE ve ↔ LSTM-AE(L) (aynı tohumlar: 11, 23, 37)
Kullanım: .venv/bin/python -u -I scripts/k65_compare.py [--boot 10000]
Çıktı: /data/results/k65/faz2_<bölüm>.csv + ekrana tablolar
"""
import argparse
import glob
import json
import os
import pathlib
import re

import numpy as np
import pandas as pd

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
TAU = 3600.0
B = 5.0
SEEDS3 = (11, 23, 37)
FRI = "Friday-02-03-2018"


def summ(eval_dir, pat):
    fs = sorted(glob.glob(str(ROOT / "results" / eval_dir / "summary_*.csv")))
    if not fs:
        return pd.DataFrame()
    S = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True).drop_duplicates(["run_id", "arm", "budget"])
    S = S[(S["arm"] == "main") & (S["budget"].astype(float) == B) & S["run_id"].str.contains(pat, regex=True)].copy()
    return S


def ttd(eval_dir, rid):
    t = pd.read_parquet(ROOT / "results" / eval_dir / f"ttd_{rid}.parquet")
    t = t[(t["arm"] == "main") & (t["budget"].astype(float) == B) & (t["variant"] == "first")]
    s = pd.Series(np.where(t["detected"].astype(bool), t["ttd"].astype(float), np.inf), index=t["ep_id"].to_numpy())
    return s, t.drop_duplicates("ep_id").set_index("ep_id")[["group", "day"]]


def ep_median(eval_dir, rids):
    """Koşu listesi -> epizod başına tohum medyanı TTD ve epizod bilgisi (katlar birleşik)."""
    cols, meta = [], []
    for r in rids:
        s, m = ttd(eval_dir, r)
        cols.append(s.rename(r))
        meta.append(m)
    if not cols:
        return pd.Series(dtype=float), pd.DataFrame(columns=["group", "day"])
    D = pd.concat(cols, axis=1)
    M = pd.concat(meta)
    M = M[~M.index.duplicated()]
    return D.median(axis=1, skipna=True), M


def ep_median_x(explore_dir, rids):
    """Kâhin eşik (eşit FA = B) TTD'leri: explore_runs çıktısı ttdx_<run>.parquet; dosyası olmayan koşu atlanır."""
    cols, meta = [], []
    for r in rids:
        p = ROOT / "results" / explore_dir / f"ttdx_{r}.parquet"
        if not p.exists():
            continue
        t = pd.read_parquet(p)
        cols.append(pd.Series(np.where(t["detected"].astype(bool), t["ttd"].astype(float), np.inf), index=t["ep_id"].to_numpy(),
                              name=r))
        meta.append(t.drop_duplicates("ep_id").set_index("ep_id")[["group", "day"]])
    if not cols:
        return pd.Series(dtype=float), pd.DataFrame(columns=["group", "day"])
    M = pd.concat(meta)
    return pd.concat(cols, axis=1).median(axis=1, skipna=True), M[~M.index.duplicated()]


def oracle_cols(explore_dir, rids):
    """Kâhin eşikte havuz tespiti ve 2018 Cuma bot tespiti / RMST₆₀ (eşit alarm maliyeti)."""
    m, M = ep_median_x(explore_dir, rids)
    if not len(m):
        return dict(det_havuz_kahin=np.nan, bot18_kahin=np.nan, rmst60_bot18_kahin=np.nan)
    fri = (M.reindex(m.index)["day"] == FRI).to_numpy()
    return dict(det_havuz_kahin=float(np.isfinite(m).mean()), bot18_kahin=float(np.isfinite(m[fri]).mean()) if fri.any() else np.nan,
                rmst60_bot18_kahin=rmst(m[fri]) if fri.any() else np.nan)


def rmst(x):
    return float(np.minimum(np.asarray(x, float), TAU).mean() / 60) if len(x) else np.nan


def boot(d, n, seed):
    if not len(d):
        return np.nan, np.nan, np.nan, np.nan
    bd = d[np.random.default_rng(seed).integers(0, len(d), size=(n, len(d)))].mean(1)
    p = float(min(1.0, 2 * min((bd <= 0).mean(), (bd >= 0).mean())))
    return float(d.mean() / 60), float(np.quantile(bd, 0.025) / 60), float(np.quantile(bd, 0.975) / 60), p


def holm(ps):
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    adj, run = np.empty_like(ps), 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def cfg_of(S):
    S = S.copy()
    S["L"] = S["run_id"].str.extract(r"_W\d+L(\d+)_")[0]
    return S


def explore_tab(name):
    p = ROOT / "results/explore_k65" / name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def perm_fri(E, rids):
    """2018 Cuma host permütasyonu (kalibre eşik): gözlenen / permütasyon ortalaması tespit, p (tohum medyanı)."""
    if E.empty:
        return np.nan, np.nan, np.nan
    e = E[E["run_id"].isin(rids) & (E["fold"].astype(str).str.startswith("fold2"))]
    if e.empty:
        return np.nan, np.nan, np.nan
    return (float(e["perm_cal.obs_det"].mean()), float(e["perm_cal.perm_det_mean"].mean()), float(e["perm_cal.p_det"].median()))


def show(title, D, fname):
    print(f"\n== {title} ==")
    if D is None or D.empty:
        print("veri yok (değerlendirme bitmemiş olabilir)")
        return
    D.to_csv(ROOT / "results/k65" / fname, index=False)
    print(D.round(3).to_string(index=False))


def sec_rule(R):
    S = summ("eval_k65", r"_k65rule$")
    E = explore_tab("explore_rule.csv")
    rows = []
    for (s, d), g in S.groupby(["sensor", "det"]):
        m, M = ep_median("eval_k65", g["run_id"])
        # 2017 epizodlarının "day" alanı küçük harfli gün adı (ör. "tuesday"); veri setini kat üzerinden ayır
        m17, _ = ep_median("eval_k65", g.loc[g["fold"] == "f17", "run_id"])
        fri = (M.reindex(m.index)["day"] == FRI).to_numpy()
        ob, pm, p = perm_fri(E, set(g["run_id"]))
        rows.append(dict(sensor=s, det=d, n_ep=len(m), det_havuz=float(np.isfinite(m).mean()), rmst60=rmst(m),
                         fa=float(g["fa_per_hour"].mean()), det17=float(np.isfinite(m17).mean()) if len(m17) else np.nan,
                         sans17=float(g.loc[g["fold"] == "f17", "chance_det_rate"].mean()),
                         bot18=float(np.isfinite(m[fri]).mean()) if fri.any() else np.nan,
                         rmst60_bot18=rmst(m[fri]) if fri.any() else np.nan, perm18_obs=ob, perm18_sans=pm, perm18_p=p,
                         **oracle_cols("explore_k65", g["run_id"])))
    show("B10 kural tabanlı referanslar (B=5; havuz 34 epizod; *_kahin: kâhin eşik, eşit FA)", pd.DataFrame(rows), "faz2_rule.csv")
    # aynı ölçütlerle ana pencere dedektörleri (eval3; tohum medyanı) -> kural ↔ model doğrudan kıyas
    ref = []
    for (s, d), g in R[R["context"] == "window"].groupby(["sensor", "det"]):
        m, M = ep_median("eval3", g["run_id"])
        m17, _ = ep_median("eval3", g.loc[g["fold"] == "f17", "run_id"])
        fri = (M.reindex(m.index)["day"] == FRI).to_numpy()
        ref.append(dict(sensor=s, det=f"{d} (ana, pencere)", n_ep=len(m), det_havuz=float(np.isfinite(m).mean()), rmst60=rmst(m),
                        fa=float(g["fa_per_hour"].mean()), det17=float(np.isfinite(m17).mean()) if len(m17) else np.nan,
                        bot18=float(np.isfinite(m[fri]).mean()) if fri.any() else np.nan,
                        rmst60_bot18=rmst(m[fri]) if fri.any() else np.nan, **oracle_cols("explore3", g["run_id"])))
    show("B10 kıyas: ana pencere dedektörleri, aynı ölçütler (eval3 kalibre eşik; *_kahin: explore3 kâhin eşik, eşit FA)",
         pd.DataFrame(ref), "faz2_rule_ref.csv")
    # bot bazında eşleştirilmiş kıyas (kâhin eşik): model ↔ rule_beacon; tek kampanya -> betimsel (işaret sayımı + medyan fark)
    pair = []
    for s in sorted(S["sensor"].unique()):
        a, Ma = ep_median_x("explore_k65", S[(S["sensor"] == s) & (S["det"] == "rule_beacon")]["run_id"])
        bots = [e for e in a.index if Ma.loc[e, "day"] == FRI]
        for d in ("maxz", "ae", "ecod", "if", "lstm"):
            b, _ = ep_median_x("explore3", R[(R["sensor"] == s) & (R["context"] == "window") & (R["det"] == d)]["run_id"])
            c = [e for e in bots if e in b.index]
            if not c:
                continue
            x, y = np.minimum(b[c].to_numpy(), TAU), np.minimum(a[c].to_numpy(), TAU)
            pair.append(dict(sensor=s, model=d, n_bot=len(c), model_once=int((x < y).sum()), kural_once=int((x > y).sum()),
                             esit=int((x == y).sum()), medyan_fark_dk=float(np.median(x - y) / 60)))
    show("B10 bot bazında: model − rule_beacon (kâhin eşik; TTD τ=60 dk'da kırpılmış; negatif = model önce)",
         pd.DataFrame(pair), "faz2_rule_pair.csv")


def sec_thin(R):
    S = summ("eval_k65", r"_k65thin__")
    if S.empty:
        return show("B6 C2 inceltme", None, "faz2_thin.csv")
    S["variant"] = S["run_id"].str.split("__").str[1]
    S["parent"] = S["run_id"].str.split("__").str[0]
    E = explore_tab("explore_thin.csv")
    rows = []
    for (s, d, v), g in S.groupby(["sensor", "det", "variant"]):
        m, M = ep_median("eval_k65", g["run_id"])
        fri = (M.reindex(m.index)["day"] == FRI).to_numpy()
        ob, pm, p = perm_fri(E, set(g["run_id"]))
        rows.append(dict(sensor=s, det=d, varyant=v, n_run=len(g), bot_tespit=float(np.isfinite(m[fri]).mean()),
                         rmst60_bot=rmst(m[fri]), fa=float(g["fa_per_hour"].mean()), perm_obs=ob, perm_sans=pm, perm_p=p))
    D = pd.DataFrame(rows)
    order = {"k0": 0, "k60": 1, "k300": 2, "j300": 3, "k900": 4}
    D = D.sort_values(["sensor", "det", "varyant"], key=lambda c: c.map(order) if c.name == "varyant" else c)
    show("B6 C2 inceltme — 2018 Cuma 10 bot (B=5; k0 = inceltmesiz kontrol)", D, "faz2_thin.csv")
    # k0 ↔ ana denkliği (yeniden üretim hattı ve yeniden eğitim)
    k0 = S[S["variant"] == "k0"]
    eq = []
    for r in k0.itertuples():
        main = r.parent.replace("_k65thin", "_main")
        p_main = ROOT / "results/eval3" / f"ttd_{main}.parquet"
        if not p_main.exists():
            continue
        a, _ = ttd("eval_k65", r.run_id)
        b, _ = ttd("eval3", main)
        c = a.index.intersection(b.index)
        eq.append(dict(run=r.run_id, n_ep=len(c), ayni_tespit=int((np.isfinite(a[c]) == np.isfinite(b[c])).sum()),
                       maks_ttd_farki_dk=float(np.nanmax(np.abs(np.where(np.isfinite(a[c]) & np.isfinite(b[c]), a[c] - b[c], 0))) / 60)
                       if len(c) else np.nan))
    show("B6 kontrol: k0 (yeniden üretilmiş öznitelik + yeniden eğitim) ↔ ana koşu, 2018 Cuma", pd.DataFrame(eq), "faz2_thin_k0.csv")


def paired_vs_main(S, R, label, boot_n, seeds=None, match_fold=lambda f: f):
    rows = []
    for (s, c, d), g in S.groupby(["sensor", "context", "det"]):
        if seeds:
            g = g[g["seed"].isin(seeds)]
        ref = R[(R["sensor"] == s) & (R["context"] == c) & (R["det"] == d) & R["seed"].isin(g["seed"]) &
                R["fold"].isin([match_fold(f) for f in g["fold"].unique()])]
        if g.empty or ref.empty:
            continue
        a, M = ep_median("eval_k65", g["run_id"])
        b, _ = ep_median("eval3", ref["run_id"])
        cm = a.index.intersection(b.index)
        d_, lo, hi, p = boot(np.minimum(a[cm].to_numpy(), TAU) - np.minimum(b[cm].to_numpy(), TAU), boot_n, 7)
        rows.append(dict(karş=label, sensor=s, context=c, det=d, n_ep=len(cm), det_v=float(np.isfinite(a[cm]).mean()),
                         det_ref=float(np.isfinite(b[cm]).mean()), rmst60_v=rmst(a[cm]), rmst60_ref=rmst(b[cm]), fark_dk=d_,
                         ci_lo=lo, ci_hi=hi, fa_v=float(g["fa_per_hour"].mean()), fa_ref=float(ref["fa_per_hour"].mean())))
    return pd.DataFrame(rows)


def sec_cf(R, boot_n):
    S = summ("eval_k65", r"_k65cf$")
    show("B9 ortak öznitelik (pencere) ↔ ana (havuz)", paired_vs_main(S, R, "cf", boot_n), "faz2_cf.csv")
    rows = []
    for d in ("if", "ecod", "ae"):
        z, n = S[(S["sensor"] == "zeek") & (S["det"] == d)], S[(S["sensor"] == "nfstream") & (S["det"] == d)]
        if z.empty or n.empty:
            continue
        a, _ = ep_median("eval_k65", z["run_id"])
        b, _ = ep_median("eval_k65", n["run_id"])
        cm = a.index.intersection(b.index)
        d_, lo, hi, p = boot(np.minimum(a[cm].to_numpy(), TAU) - np.minimum(b[cm].to_numpy(), TAU), boot_n, 11)
        rows.append(dict(test=f"Zeek − NFStream | pencere {d} (ortak öznitelik)", n_ep=len(cm), rmst60_zeek=rmst(a[cm]),
                         rmst60_nf=rmst(b[cm]), fark_dk=d_, ci_lo=lo, ci_hi=hi, p=p))
    D = pd.DataFrame(rows)
    if len(D):
        D["p_holm"] = holm(D["p"].to_numpy())
    show("B9 ortak öznitelikte sensör karşılaştırması (bootstrap p, 3 test içinde Holm)", D, "faz2_cf_sensor.csv")


def sec_nx(R, boot_n):
    S = summ("eval_k65", r"_k65nx$")
    D = paired_vs_main(S, R, "nx", boot_n, match_fold=lambda f: f.replace("_nx", ""))
    E = explore_tab("explore_nx.csv")
    if len(D) and not E.empty:
        extra = []
        for r in D.itertuples():
            ids = set(S[(S["sensor"] == r.sensor) & (S["context"] == r.context) & (S["det"] == r.det)]["run_id"])
            extra.append(perm_fri(E, ids))
        D[["perm18_obs", "perm18_sans", "perm18_p"]] = pd.DataFrame(extra, index=D.index)
    show("B7 kirli eğitim (etiket destekli dışlama yok) ↔ ana; 2018 (11 epizod)", D, "faz2_nx.csv")


def sec_seq(R, boot_n):
    S = cfg_of(summ("eval_k65", r"_aeseq_.*_k65seq$"))
    if S.empty:
        return show("B8 sekans girdili Dense AE", None, "faz2_seq.csv")
    RL = cfg_of(summ("eval_L", r"_lstm_.*_abl$"))
    rows = []
    for (s, L), g in S.groupby(["sensor", "L"]):
        a, M = ep_median("eval_k65", g["run_id"])
        refs = {"Dense AE (W)": ("eval3", R[(R["sensor"] == s) & (R["context"] == "window") & (R["det"] == "ae") & R["seed"].isin(SEEDS3)])}
        if L == "30":
            refs[f"LSTM-AE (L={L})"] = ("eval3", R[(R["sensor"] == s) & (R["det"] == "lstm") & R["seed"].isin(SEEDS3)])
        else:
            refs[f"LSTM-AE (L={L})"] = ("eval_L", RL[(RL["sensor"] == s) & (RL["L"] == L) & RL["seed"].isin(SEEDS3)])
        a17, _ = ep_median("eval_k65", g.loc[g["fold"] == "f17", "run_id"])
        for name, (ed, ref) in refs.items():
            if ref.empty:
                continue
            b, _ = ep_median(ed, ref["run_id"])
            cm = a.index.intersection(b.index)
            d_, lo, hi, p = boot(np.minimum(a[cm].to_numpy(), TAU) - np.minimum(b[cm].to_numpy(), TAU), boot_n, 13)
            rows.append(dict(sensor=s, L=int(L), referans=name, n_ep=len(cm), det_aeseq=float(np.isfinite(a[cm]).mean()),
                             det_ref=float(np.isfinite(b[cm]).mean()), rmst60_aeseq=rmst(a[cm]), rmst60_ref=rmst(b[cm]),
                             fark_dk=d_, ci_lo=lo, ci_hi=hi, fa_aeseq=float(g["fa_per_hour"].mean()),
                             fa_ref=float(ref["fa_per_hour"].mean()), det17_aeseq=float(np.isfinite(a17).mean()) if len(a17) else np.nan,
                             sans17_aeseq=float(g.loc[g["fold"] == "f17", "chance_det_rate"].mean())))
    show("B8 sekans girdili Dense AE (aeseq) ↔ referanslar; tohumlar 11, 23, 37; havuz", pd.DataFrame(rows), "faz2_seq.csv")


def pair_row(label, a, b, boot_n, seed, extra=None):
    cm = a.index.intersection(b.index)
    if not len(cm):
        return None
    d_, lo, hi, p = boot(np.minimum(a[cm].to_numpy(), TAU) - np.minimum(b[cm].to_numpy(), TAU), boot_n, seed)
    r = dict(karsilastirma=label, n_ep=len(cm), det_a=float(np.isfinite(a[cm]).mean()), det_b=float(np.isfinite(b[cm]).mean()),
             rmst60_a=rmst(a[cm]), rmst60_b=rmst(b[cm]), fark_dk=d_, ci_lo=lo, ci_hi=hi, p=p)
    r.update(extra or {})
    return r


def sec_last(R, boot_n):
    """V23: son pencere skoru (__last) ↔ aynı modelin sekans ortalaması skoru ve tek pencereli Dense AE (tohum 11/23/37)."""
    S = summ("eval_k65", r"_k65last__last$")
    if S.empty:
        return show("V23 son pencere skoru", None, "r2_last.csv")
    SEQ = summ("eval_k65", r"_aeseq_.*_k65seq$")
    rows = []
    for (s, d), g in S.groupby(["sensor", "det"]):
        a, _ = ep_median("eval_k65", g["run_id"])
        ax, _ = ep_median_x("explore_k65", g["run_id"])
        fa = float(g["fa_per_hour"].mean())
        if d == "lstm":
            mean_ids, mean_dir = R[(R["sensor"] == s) & (R["det"] == "lstm") & R["seed"].isin(g["seed"])]["run_id"], "eval3"
        else:
            mean_ids = SEQ[(SEQ["sensor"] == s) & SEQ["run_id"].str.contains("_W300L30_") & SEQ["seed"].isin(g["seed"])]["run_id"]
            mean_dir = "eval_k65"
        ae_ids = R[(R["sensor"] == s) & (R["context"] == "window") & (R["det"] == "ae") & R["seed"].isin(g["seed"])]["run_id"]
        refs = [(f"{d} son pencere − {d} sekans ortalaması", mean_dir, mean_ids), (f"{d} son pencere − Dense AE", "eval3", ae_ids)]
        for name, ed, ids in refs:
            b, _ = ep_median(ed, ids)
            r = pair_row(name, a, b, boot_n, 21, dict(sensor=s, olcut="kalibre", fa_a=fa))
            if r:
                rows.append(r)
            bx, _ = ep_median_x("explore3" if ed == "eval3" else "explore_k65", ids)
            r = pair_row(name, ax, bx, boot_n, 22, dict(sensor=s, olcut="eşit FA"))
            if r:
                rows.append(r)
    show("V23 son pencere skoru ↔ sekans ortalaması ve Dense AE (havuz; LSTM tohum 11, aeseq 11/23/37; referanslar aynı tohumlar)", pd.DataFrame(rows), "r2_last.csv")


def sec_dsvdd(R, boot_n):
    """V24: Deep SVDD ↔ Dense AE ve ECOD (aynı bağlam, aynı tohumlar)."""
    S = summ("eval_k65", r"_dsvdd_.*_k65dsvdd$")
    if S.empty:
        return show("V24 Deep SVDD", None, "r2_dsvdd.csv")
    E = explore_tab("explore_dsvdd.csv")
    rows, cfg = [], []
    for (s, c), g in S.groupby(["sensor", "context"]):
        a, M = ep_median("eval_k65", g["run_id"])
        ax, _ = ep_median_x("explore_k65", g["run_id"])
        m17, _ = ep_median("eval_k65", g.loc[g["fold"] == "f17", "run_id"])
        fri = (M.reindex(a.index)["day"] == FRI).to_numpy()
        ob, pm, pp = perm_fri(E, set(g["run_id"]))
        cfg.append(dict(sensor=s, context=c, det_havuz=float(np.isfinite(a).mean()), rmst60=rmst(a), fa=float(g["fa_per_hour"].mean()),
                        det17=float(np.isfinite(m17).mean()) if len(m17) else np.nan,
                        sans17=float(g.loc[g["fold"] == "f17", "chance_det_rate"].mean()),
                        bot18=float(np.isfinite(a[fri]).mean()) if fri.any() else np.nan, perm18_p=pp,
                        det_kahin=float(np.isfinite(ax).mean()) if len(ax) else np.nan, rmst60_kahin=rmst(ax) if len(ax) else np.nan))
        for ref in ("ae", "ecod"):
            ids = R[(R["sensor"] == s) & (R["context"] == c) & (R["det"] == ref) & R["seed"].isin(g["seed"].unique() if ref == "ae" else [11])]["run_id"]
            b, _ = ep_median("eval3", ids)
            r = pair_row(f"Deep SVDD − {ref}", a, b, boot_n, 31, dict(sensor=s, context=c, olcut="kalibre"))
            if r:
                rows.append(r)
            bx, _ = ep_median_x("explore3", ids)
            r = pair_row(f"Deep SVDD − {ref}", ax, bx, boot_n, 32, dict(sensor=s, context=c, olcut="eşit FA"))
            if r:
                rows.append(r)
    show("V24 Deep SVDD yapılandırmaları (havuz; tohum 11, 23, 37)", pd.DataFrame(cfg), "r2_dsvdd_cfg.csv")
    show("V24 Deep SVDD ↔ Dense AE ve ECOD", pd.DataFrame(rows), "r2_dsvdd.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--only", default="rule,thin,cf,nx,seq,last,dsvdd")
    a = ap.parse_args()
    (ROOT / "results/k65").mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    pd.set_option("display.max_columns", 40)
    R = summ("eval3", r"_main$")
    print(f"*** KEŞİFSEL (K65 Faz 2) *** B={B:.0f}; fark = varyant − referans (RMST₆₀ dk; negatif = varyant daha hızlı)")
    only = set(a.only.split(","))
    if "rule" in only:
        sec_rule(R)
    if "thin" in only:
        sec_thin(R)
    if "cf" in only:
        sec_cf(R, a.boot)
    if "nx" in only:
        sec_nx(R, a.boot)
    if "seq" in only:
        sec_seq(R, a.boot)
    if "last" in only:
        sec_last(R, a.boot)
    if "dsvdd" in only:
        sec_dsvdd(R, a.boot)
    print(f"\nDosyalar: {ROOT / 'results/k65'}")


if __name__ == "__main__":
    main()
