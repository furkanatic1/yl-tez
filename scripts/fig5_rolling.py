#!/usr/bin/env python3
"""Fig. 5 (K63, exploratory): label-free rolling recalibration.
Left: observed test false alarms per hour for each configuration, validation threshold vs rolling window, by test set
(horizontal bars: medians). Right: 2018 Friday, RMST60 difference rolling - validation with 95% bootstrap CI.
Input: /data/results/rolling/summary.csv (scripts/rolling_recal.py). Output: /data/results/figures/fig5_rolling_<lang>.{pdf,png}
Usage: .venv/bin/python -I scripts/fig5_rolling.py --lang en|tr"""
import argparse
import os
import pathlib

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
COL = {"if": "tab:blue", "ecod": "tab:green", "ae": "tab:red", "lstm": "tab:purple", "maxz": "tab:gray"}
T = {"en": dict(sets={"f17": "2017 (4 test days)", "fold1": "2018 Thursday", "fold2": "2018 Friday"},
                y="False alarms per hour (test)", val="validation threshold", roll="rolling window", target="target B=5",
                title="2018 Friday: effect on time to detect",
                x="RMST\u2086\u2080 difference, rolling \u2212 validation (min; negative = earlier)",
                det={"if": "IF", "ecod": "ECOD", "ae": "Dense AE", "lstm": "LSTM-AE", "maxz": "max |z|"},
                sens={"ze": "Zeek", "nf": "NFStream"}, ctx={"flow": "flow", "wind": "window"}),
     "tr": dict(sets={"f17": "2017 (4 test günü)", "fold1": "2018 Perşembe", "fold2": "2018 Cuma"},
                y="Saatte yanlış alarm (test)", val="doğrulama eşiği", roll="kayan pencere", target="hedef B=5",
                title="2018 Cuma: tespit süresine etki",
                x="RMST\u2086\u2080 farkı, kayan \u2212 doğrulama (dk; negatif = daha erken)",
                det={"if": "IF", "ecod": "ECOD", "ae": "Yoğun AE", "lstm": "LSTM-AE", "maxz": "max |z|"},
                sens={"ze": "Zeek", "nf": "NFStream"}, ctx={"flow": "akış", "wind": "pencere"})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en", choices=["en", "tr"])
    a = ap.parse_args()
    t = T[a.lang]
    D = pd.read_csv(ROOT / "results/rolling/summary.csv")
    D[["s", "c", "d"]] = D["cfg"].str.split("|", expand=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw=dict(width_ratios=[1, 1.15]))
    rng = np.random.default_rng(1)
    for i, k in enumerate(("f17", "fold1", "fold2")):
        g = D[D["kat"] == k]
        for j, (col, mk) in enumerate((("fa_static", "o"), ("fa_rolling", "s"))):
            x0 = i + (-0.17 if j == 0 else 0.17)
            ax.scatter(x0 + rng.uniform(-0.07, 0.07, len(g)), g[col], s=14, marker=mk, c=[COL[d] for d in g["d"]], alpha=.75)
            ax.hlines(g[col].median(), x0 - 0.11, x0 + 0.11, color="k", lw=1.6)
    ax.axhline(5, ls="--", lw=.8, color="k")
    ax.text(2.45, 5.2, t["target"], fontsize=8)
    ax.set_xticks(range(3), [t["sets"][k] for k in ("f17", "fold1", "fold2")])
    ax.set_ylabel(t["y"])
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=.3)
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color="0.35", label=t["val"]),
                       plt.Line2D([], [], marker="s", ls="", color="0.35", label=t["roll"])], loc="upper right")
    F = D[D["kat"] == "fold2"].copy()
    order = [(s, c, d) for c in ("flow", "wind") for s in ("ze", "nf") for d in ("if", "ecod", "ae", "lstm", "maxz")]
    F["o"] = F.apply(lambda r: order.index((r["s"], r["c"], r["d"])), axis=1)
    F = F.sort_values("o").reset_index(drop=True)
    y = np.arange(len(F))[::-1]
    for yy, r in zip(y, F.itertuples()):
        bx.plot([r.ci_lo, r.ci_hi], [yy, yy], color=COL[r.d], lw=2)
        bx.plot(r.diff_min, yy, "o", color=COL[r.d])
    nflow = int((F["c"] == "flow").sum())
    if 0 < nflow < len(F):
        bx.axhline(y[nflow - 1] - 0.5, color="k", lw=.8)
    bx.axvline(0, color="k", lw=.8)
    bx.set_yticks(y, [f"{t['sens'][r.s]} {t['ctx'][r.c]} {t['det'][r.d]}" for r in F.itertuples()])
    bx.set_xlabel(t["x"])
    bx.set_title(t["title"])
    bx.grid(axis="x", alpha=.3)
    fig.tight_layout()
    od = ROOT / "results/figures"
    od.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(od / f"fig5_rolling_{a.lang}.{ext}", dpi=200, bbox_inches="tight")
    print(f"written: {od}/fig5_rolling_{a.lang}.pdf/png")


if __name__ == "__main__":
    main()
