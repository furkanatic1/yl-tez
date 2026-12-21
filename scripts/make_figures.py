#!/usr/bin/env python3
"""Makale / tez şekilleri (K59 sonrası kaynaklar; yalnız okuma, model ve ham veri yok).

  fig1_detection_curves : kümülatif tespit eğrisi, B=5, havuz (34 epizod; tohum medyanı TTD)   [eval3]
  fig2_c2_permutation   : 2018 Cuma (10 Bot) tespit oranı ↔ host permütasyonu (ort. ve %95), kalibre + kâhin eşik [explore3]
  fig3_xcal             : Cuma testinde eşik Çar doğrulaması → Per kalibrasyonu: FA/saat ve RMST₆₀ değişimi   [stats_ext/xcal.csv]
  fig4_beacon_xai       : 2018 Cuma bot tespiti (beacon ablasyonu) + XAI'de beacon ailesi payı (alarm kümesi)    [stats_abl, xai]
Kullanım: .venv/bin/python -I scripts/make_figures.py [--lang tr|en] [--only 1,2,3,4]
Çıktı: /data/results/figures/<ad>_<dil>.{pdf,png}
"""
import argparse
import glob
import os
import pathlib

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
OD = ROOT / "results/figures"
DETS = ["if", "ecod", "ae", "lstm", "maxz"]
DN = {"if": "IF", "ecod": "ECOD", "ae": "Dense AE", "lstm": "LSTM-AE", "maxz": "max-|z|"}  # metinle aynı ad (K65 R1)
COL = {"if": "#1f77b4", "ecod": "#2ca02c", "ae": "#d62728", "lstm": "#9467bd", "maxz": "#7f7f7f"}
SN = {"zeek": "Zeek", "nfstream": "NFStream"}
T = {"tr": dict(flow="akış", window="pencere (W=300 s)", ttd="Tespit süresi (dk)", det="Tespit edilen epizod oranı",
                obs="gözlenen", perm="host permütasyonu (ort., %95)", cal="Kalibre eşik (B=5)", ora="Kâhin eşik (test FA = 5/sa)",
                fa="Testte yanlış alarm / saat", rm="RMST₆₀ (dk; küçük = hızlı)", val="eşik: Çar doğrulaması", calp="eşik: Per (ayrı gün)",
                tgt="hedef B=5", bot="2018 Cuma bot tespiti (10 bot)", ref="referans", nob="beacon yok", nai="naif periyodiklik",
                share="Beacon ailesi payı (alarm açıklamaları)"),
     "en": dict(flow="flow", window="window (W=300 s)", ttd="Time to detect (min)", det="Fraction of episodes detected",
                obs="observed", perm="host permutation (mean, 95%)", cal="Calibrated threshold (B=5)", ora="Oracle threshold (test FA = 5/h)",
                fa="Test false alarms / hour", rm="RMST₆₀ (min; lower = faster)", val="threshold: Wed validation", calp="threshold: Thu (separate day)",
                tgt="target B=5", bot="2018 Friday bot detection (10 bots)", ref="reference", nob="no beacon", nai="naive periodicity",
                share="Beacon family share (alarm explanations)")}


def save(fig, name, lang):
    OD.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OD / f"{name}_{lang}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"yazıldı: {OD / name}_{lang}.pdf/png")


def fig1(t):
    S = pd.concat([pd.read_csv(f) for f in glob.glob(str(ROOT / "results/eval3/summary_*.csv"))], ignore_index=True)
    S = S[S["run_id"].str.endswith("_main") & (S["arm"] == "main") & (S["budget"] == 5.0)].drop_duplicates("run_id")
    E = []
    for r in S.itertuples():
        x = pd.read_parquet(ROOT / f"results/eval3/ttd_{r.run_id}.parquet")
        x = x[(x["arm"] == "main") & (x["budget"].astype(float) == 5.0) & (x["variant"] == "first")]
        E.append(pd.DataFrame(dict(sensor=r.sensor, context=r.context, det=r.det, ep=x["ep_id"].to_numpy(),
                                   ttd=np.where(x["detected"].astype(bool), x["ttd"].astype(float), np.inf))))
    E = pd.concat(E).groupby(["sensor", "context", "det", "ep"], as_index=False)["ttd"].median()
    grid = np.linspace(0, 60, 241)
    fig, ax = plt.subplots(2, 2, figsize=(9, 6.5), sharex=True, sharey=True)
    for i, s in enumerate(("zeek", "nfstream")):
        for j, c in enumerate(("flow", "window")):
            a = ax[i, j]
            for d in DETS:
                g = E[(E.sensor == s) & (E.context == c) & (E.det == d)]["ttd"].to_numpy() / 60
                if not len(g):
                    continue
                a.step(grid, [(np.maximum(g, 0) <= m).mean() for m in grid], where="post", color=COL[d], label=DN[d], lw=1.6)
            a.set_title(f"{SN[s]} · {t[c]}", fontsize=10)
            a.grid(alpha=.3)
            if i == 1:
                a.set_xlabel(t["ttd"])
            if j == 0:
                a.set_ylabel(t["det"])
    ax[0, 1].legend(fontsize=8, loc="upper left")
    ax[0, 0].set_ylim(0, 1)
    return fig


def fig2(t):
    X = pd.concat([pd.read_csv(f) for f in glob.glob(str(ROOT / "results/explore3/explore_*.csv"))], ignore_index=True)
    X = X[(X["fold"] == "fold2") & X["run_id"].str.endswith("_main")].drop_duplicates("run_id")
    X["cfg"] = X["sensor"].map(SN) + " " + X["context"].map({"flow": t["flow"], "window": t["window"].split(" ")[0]}) + " " + X["det"].map(DN)
    G = X.groupby(["sensor", "context", "det", "cfg"], as_index=False).mean(numeric_only=True)
    G["o"] = G["context"].map({"flow": 0, "window": 1}) * 10 + G["sensor"].map({"zeek": 0, "nfstream": 5}) + G["det"].map({d: k for k, d in enumerate(DETS)})
    G = G.sort_values("o").reset_index(drop=True)
    fig, ax = plt.subplots(1, 2, figsize=(10, 6), sharey=True)
    for a, (pre, title) in zip(ax, (("perm_cal", t["cal"]), ("perm_oracle", t["ora"]))):
        y = np.arange(len(G))
        a.hlines(y, 0, G[f"{pre}.perm_det_p95"], color="#bbbbbb", lw=5, label=t["perm"])
        a.plot(G[f"{pre}.perm_det_mean"], y, "|", color="#555555", ms=10)
        obs = G[f"{pre}.obs_det"] if pre == "perm_cal" else G["oracle.det_rate"]
        a.scatter(obs, y, c=[COL[d] for d in G["det"]], s=40, zorder=3, label=t["obs"])
        a.axhline(G["context"].eq("flow").sum() - .5, color="k", lw=.6)
        a.set_xlim(-.02, 1.02)
        a.set_title(title, fontsize=10)
        a.set_xlabel(t["det"])
        a.grid(axis="x", alpha=.3)
    ax[0].set_yticks(np.arange(len(G)), G["cfg"], fontsize=8)
    ax[0].invert_yaxis()
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=8, loc="lower center", ncol=2, bbox_to_anchor=(0.55, -0.04), frameon=False)
    return fig


def fig3(t):
    D = pd.read_csv(ROOT / "results/stats_ext/xcal.csv")
    D["o"] = D["context"].map({"flow": 0, "window": 1}) * 10 + D["sensor"].map({"zeek": 0, "nfstream": 5}) + D["det"].map({d: k for k, d in enumerate(DETS)})
    D = D.sort_values("o").reset_index(drop=True)
    lab = D["sensor"].map(SN) + " " + D["context"].map({"flow": t["flow"], "window": t["window"].split(" ")[0]}) + " " + D["det"].map(DN)
    y = np.arange(len(D))
    fig, ax = plt.subplots(1, 2, figsize=(10, 6), sharey=True)
    for a, (v, c, xl) in zip(ax, (("fa_val", "fa_cal", t["fa"]), ("rmst60_val", "rmst60_cal", t["rm"]))):
        for k, r in D.iterrows():
            a.annotate("", xy=(r[c], k), xytext=(r[v], k), arrowprops=dict(arrowstyle="->", color=COL[r.det], lw=1.3))
        a.scatter(D[v], y, facecolors="none", edgecolors=[COL[d] for d in D["det"]], s=36, label=t["val"], zorder=3)
        a.scatter(D[c], y, color=[COL[d] for d in D["det"]], s=36, label=t["calp"], zorder=3)
        a.axhline((D["context"] == "flow").sum() - .5, color="k", lw=.6)
        a.set_xlabel(xl)
        a.grid(axis="x", alpha=.3)
    ax[0].axvline(5, color="k", ls="--", lw=.8)
    ax[0].text(5.3, len(D) - .6, t["tgt"], fontsize=8)
    ax[1].set_xlim(0, 62)
    ax[0].set_yticks(y, lab, fontsize=8)
    ax[0].invert_yaxis()
    h, l2 = ax[0].get_legend_handles_labels()
    fig.legend(h, l2, fontsize=8, loc="lower center", ncol=2, bbox_to_anchor=(0.55, -0.04), frameon=False)
    return fig


def fig4(t):
    A = pd.read_csv(ROOT / "results/stats_abl/abl_compare.csv")
    F = pd.read_csv(ROOT / "results/xai/xai_family.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    rows = [(s, d) for s in ("zeek", "nfstream") for d in ("if", "ae")]
    x = np.arange(len(rows))
    for k, (lab, key, col) in enumerate(((t["ref"], None, "#444444"), (t["nob"], "beacon yok", "#e6a000"), (t["nai"], "beacon naif", "#b0b0b0"))):
        v = []
        for s, d in rows:
            g = A[(A["sensor"] == s) & (A["det"] == d) & (A["ablasyon"] == (key or "beacon yok"))]
            v.append(float(g["bot18_det_ref" if key is None else "bot18_det_abl"].iloc[0]) if len(g) else np.nan)
        b = ax[0].bar(x + (k - 1) * .27, v, .27, color=col, label=lab)
        ax[0].bar_label(b, labels=[f"{z:.1f}" if np.isfinite(z) else "" for z in v], fontsize=7, padding=1)
    ax[0].set_xticks(x, [f"{SN[s]}\n{DN[d]}" for s, d in rows], fontsize=8)
    ax[0].set_ylim(0, 1.12)
    ax[0].set_title(t["bot"], fontsize=10)
    ax[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False)
    g = F[(F["kat"] == "fold2") & (F["kume"] == "alarm") & (F["family"] == "beacon") & F["cfg"].str.contains("wind")].copy()
    g["s"], g["d"] = g["cfg"].str[:2].map({"ze": "zeek", "nf": "nfstream"}), g["cfg"].str.split("|").str[2]
    g = g.sort_values(["s", "imp"], ascending=[False, False])
    ax[1].barh(np.arange(len(g)), g["imp"], color=[COL[d] for d in g["d"]])
    ax[1].set_yticks(np.arange(len(g)), [f"{SN[s]} {DN[d]}" for s, d in zip(g["s"], g["d"])], fontsize=8)
    ax[1].invert_yaxis()
    ax[1].set_xlim(0, 1)
    ax[1].set_title(t["share"], fontsize=10)
    ax[1].grid(axis="x", alpha=.3)
    fig.tight_layout()
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="tr", choices=["tr", "en"])
    ap.add_argument("--only", default="1,2,3,4")
    a = ap.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    names = {"1": ("fig1_detection_curves", fig1), "2": ("fig2_c2_permutation", fig2), "3": ("fig3_xcal", fig3),
             "4": ("fig4_beacon_xai", fig4)}
    missing = []
    for k in a.only.split(","):
        n, f = names[k]
        try:
            save(f(T[a.lang]), n, a.lang)
        except FileNotFoundError as e:
            print(f"EKSİK {n}: {e}")
            missing.append(n)
    if missing:
        raise SystemExit(f"HATA: {len(missing)} şekil üretilemedi (girdi yok): {', '.join(missing)}")


if __name__ == "__main__":
    main()
