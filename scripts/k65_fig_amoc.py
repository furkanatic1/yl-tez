#!/usr/bin/env python3
"""K65 R2 V20 (keşifsel): AMOC benzeri eğri — alarm bütçesi B ∈ {1, 5, 20} için kalibre eşikte gerçekleşen yanlış alarm/saat
↔ RMST₆₀ (havuz, 34 epizod). Girdi: k65_r2.py çıktısı r2_amoc.csv. Model ya da ham veri okumaz.
Kullanım: python k65_fig_amoc.py --csv r2_amoc.csv --out-dir <şekil dizini> [--lang tr|en]
Çıktı: fig7_amoc_<dil>.{pdf,png}"""
import argparse
import pathlib

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

COL = {"IF": "#1f77b4", "ECOD": "#2ca02c", "AE": "#d62728", "LSTM-AE": "#9467bd", "max-|z|": "#7f7f7f"}
T = {"tr": dict(fa="Testte gerçekleşen yanlış alarm / saat (kalibre eşik; logaritmik eksen)", rm="RMST₆₀ (dk; küçük = hızlı)",
                flow="akış", window="pencere", ae="AE (yoğun)", note="noktalar: B = 1, 5, 20 alarm/sa"),
     "en": dict(fa="Realised false alarms / hour on test days (calibrated; log axis)", rm="RMST₆₀ (min; lower = faster)",
                flow="flow", window="window", ae="Dense AE", note="points: B = 1, 5, 20 alarms/h")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--lang", default="tr", choices=["tr", "en"])
    a = ap.parse_args()
    t = T[a.lang]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    d = pd.read_csv(a.csv)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for k, (s, title) in enumerate((("zeek", "Zeek"), ("nfstream", "NFStream"))):
        x = ax[k]
        for (c, det), g in d[d["sensor"] == s].groupby(["context", "det"]):
            g = g.sort_values("B")
            x.plot(g["fa"], g["rmst60"], ls="-" if c == "window" else "--", marker="s" if c == "window" else "o", ms=4,
                   color=COL[det], lw=1.4, alpha=0.9)
        x.axvline(5, color="k", ls=":", lw=.8)
        x.set_xscale("log")
        x.set_title(title, fontsize=10)
        x.set_xticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
        x.minorticks_off()
        x.grid(alpha=.25, lw=.5)
        x.set_ylim(0, 62)
    ax[0].set_ylabel(t["rm"])
    fig.text(0.5, 0.0, t["fa"], ha="center", va="top")
    ax[1].text(0.98, 0.02, t["note"], transform=ax[1].transAxes, ha="right", va="bottom", fontsize=7.5, color="#444444")
    hd = [Line2D([], [], color=COL[k], lw=2, label=(t["ae"] if k == "AE" else k)) for k in COL]
    hd += [Line2D([], [], color="#555555", ls="-", marker="s", ms=4, label=t["window"]),
           Line2D([], [], color="#555555", ls="--", marker="o", ms=4, label=t["flow"])]
    fig.legend(handles=hd, fontsize=8, loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.1), frameon=False)
    od = pathlib.Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(od / f"fig7_amoc_{a.lang}.{ext}", dpi=200, bbox_inches="tight")
    print(f"yazıldı: {od}/fig7_amoc_{a.lang}.pdf/png")


if __name__ == "__main__":
    main()
