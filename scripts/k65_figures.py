#!/usr/bin/env python3
"""K65 A8 (keşifsel): alarm maliyeti ↔ tespit süresi ve örnek düzeyi PR-AUC ↔ tespit süresi (havuz, 18 yapılandırma).

  fig6_cost_tradeoff : (a) kalibre eşikte gerçekleşen FA/saat ↔ RMST₆₀; ok, aynı yapılandırmanın eşit FA'daki (kâhin, 5/sa)
                       RMST₆₀'ına gider. (b) PR-AUC ↔ eşit FA'daki RMST₆₀; Spearman (kalibre ve eşit FA) şekil üstünde.
Girdi: k65_stats_extra.py çıktıları config_table.csv (kalibre) ve config_table_oracle.csv (kâhin), satır kapsamı "havuz".
Kullanım: python k65_figures.py --in-dir <config_table*.csv dizini> --out-dir <şekil dizini> [--lang tr|en]
Model ya da ham veri okumaz.
"""
import argparse
import pathlib

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

DNL = {"tr": {"if": "IF", "ecod": "ECOD", "ae": "AE (yoğun)", "lstm": "LSTM-AE", "maxz": "max-|z|"},
       "en": {"if": "IF", "ecod": "ECOD", "ae": "Dense AE", "lstm": "LSTM-AE", "maxz": "max-|z|"}}
COL = {"if": "#1f77b4", "ecod": "#2ca02c", "ae": "#d62728", "lstm": "#9467bd", "maxz": "#7f7f7f"}
MK = {"flow": "o", "window": "s"}
T = {"tr": dict(fa="Testte gerçekleşen yanlış alarm / saat (kalibre eşik)", rm="RMST₆₀ (dk; küçük = hızlı)",
                pr="Örnek düzeyinde PR-AUC", rmo="RMST₆₀, eşit FA (dk)", tgt="hedef B=5",
                a="(a) Hız, alarm maliyetiyle alınıyor", b="(b) PR-AUC, eşit maliyetteki hızı öngörmüyor",
                arrow="ok: aynı yapılandırma eşit FA'da (5/sa)", flow="akış", window="pencere", zeek="Zeek (dolu)",
                nf="NFStream (boş)", rho="Spearman ρ: kalibre eşik {c}, eşit FA {o}"),
     "en": dict(fa="Realised false alarms / hour on test days (calibrated)", rm="RMST₆₀ (min; lower = faster)",
                pr="Instance-level PR-AUC", rmo="RMST₆₀ at equal FA (min)", tgt="target B=5",
                a="(a) Speed is bought with alarms", b="(b) PR-AUC does not predict equal-cost speed",
                arrow="arrow: same configuration at equal FA (5/h)", flow="flow", window="window", zeek="Zeek (filled)",
                nf="NFStream (hollow)", rho="Spearman ρ: calibrated {c}, equal FA {o}")}


def spearman(x, y):
    rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    return float(np.corrcoef(rx, ry)[0, 1])


def fmt(v, lang):
    s = f"{v:.2f}"
    return s.replace(".", ",").replace("-", "−") if lang == "tr" else s.replace("-", "−")


def pt(ax, x, y, r, **kw):
    filled = r.sensor == "zeek"
    ax.scatter(x, y, marker=MK[r.context], s=46, zorder=3, linewidths=1.3, edgecolors=COL[r.det],
               facecolors=COL[r.det] if filled else "white", **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--lang", default="tr", choices=["tr", "en"])
    a = ap.parse_args()
    t = T[a.lang]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    ind = pathlib.Path(a.in_dir)
    c = pd.read_csv(ind / "config_table.csv")
    o = pd.read_csv(ind / "config_table_oracle.csv")
    k = ["sensor", "context", "det"]
    h = c[c["scope"] == "havuz"].merge(o[o["scope"] == "havuz"][k + ["rmst60_min"]], on=k, suffixes=("", "_or"))
    assert len(h) == 18, len(h)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.3))
    for r in h.itertuples():
        ax[0].annotate("", xy=(5.0, r.rmst60_min_or), xytext=(r.fa_per_hour, r.rmst60_min),
                       arrowprops=dict(arrowstyle="->", color=COL[r.det], lw=0.9, alpha=0.55, shrinkA=4, shrinkB=2))
        pt(ax[0], r.fa_per_hour, r.rmst60_min, r)
        pt(ax[1], r.pr_auc, r.rmst60_min_or, r)
    ax[0].axvline(5, color="k", ls="--", lw=.8)
    ax[0].text(5.2, 58.5, t["tgt"], fontsize=8, va="top")
    ax[0].set_xlabel(t["fa"])
    ax[0].set_ylabel(t["rm"])
    ax[0].set_title(t["a"], fontsize=10)
    ax[0].text(0.98, 0.02, t["arrow"], transform=ax[0].transAxes, ha="right", va="bottom", fontsize=7.5, color="#444444")
    rc, ro = spearman(h["pr_auc"], h["rmst60_min"]), spearman(h["pr_auc"], h["rmst60_min_or"])
    ax[1].set_xlabel(t["pr"])
    ax[1].set_ylabel(t["rmo"])
    ax[1].set_title(t["b"], fontsize=10)
    ax[1].text(0.98, 0.97, t["rho"].format(c=fmt(rc, a.lang), o=fmt(ro, a.lang)), transform=ax[1].transAxes,
               ha="right", va="top", fontsize=8)
    for x in ax:
        x.set_ylim(15, 60)
        x.grid(alpha=.25, lw=.5)
    DN = DNL[a.lang]
    hd = [Line2D([], [], ls="", marker="s", ms=7, mfc=COL[d], mec=COL[d], label=DN[d]) for d in DN]
    hd += [Line2D([], [], ls="", marker=MK[cx], ms=7, mfc="#999999", mec="#999999", label=t[cx]) for cx in MK]
    hd += [Line2D([], [], ls="", marker="o", ms=7, mfc="#555555", mec="#555555", label=t["zeek"]),
           Line2D([], [], ls="", marker="o", ms=7, mfc="white", mec="#555555", label=t["nf"])]
    fig.legend(handles=hd, fontsize=8, loc="lower center", ncol=9, bbox_to_anchor=(0.5, -0.06), frameon=False,
               handletextpad=0.3, columnspacing=1.0)
    od = pathlib.Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(od / f"fig6_cost_tradeoff_{a.lang}.{ext}", dpi=200, bbox_inches="tight")
    print(f"yazıldı: {od}/fig6_cost_tradeoff_{a.lang}.pdf/png; Spearman kalibre {rc:.2f}, eşit FA {ro:.2f}")


if __name__ == "__main__":
    main()
