#!/usr/bin/env python3
"""K72 impact: primary tests and per-configuration results with K55 thresholds (eval3/stats3) vs K72 thresholds
(eval4/stats4; validation 'blocks' shorter than half a block not counted). Usage: .venv/bin/python -I scripts/compare_k72.py"""
import os
import pathlib

import pandas as pd

R = pathlib.Path(os.environ.get("YL_DATA", "/data")) / "results"
a = pd.read_csv(R / "stats3/primary_tests.csv")
b = pd.read_csv(R / "stats4/primary_tests.csv")
m = a.merge(b, on=["family", "test"], suffixes=("_k55", "_k72"))
cols = ["test", "diff_min_k55", "diff_min_k72", "ci_lo_k72", "ci_hi_k72", "p_holm_k55", "p_holm_k72", "det_A_k55", "det_A_k72",
        "det_B_k55", "det_B_k72"]
pd.set_option("display.width", 220)
print(m[cols].round(3).to_string(index=False))
sig = lambda p: p < 0.05  # noqa: E731
chg = m[sig(m["p_holm_k55"]) != sig(m["p_holm_k72"])]
print(f"\nHolm-significance changed in {len(chg)}/{len(m)} tests" + (": " + "; ".join(chg["test"]) if len(chg) else ""))
sgn = m[(m["diff_min_k55"] * m["diff_min_k72"]) < 0]
print(f"sign of difference changed in {len(sgn)}/{len(m)} tests" + (": " + "; ".join(sgn["test"]) if len(sgn) else ""))
print(f"max |change in diff| = {(m['diff_min_k72'] - m['diff_min_k55']).abs().max():.2f} min")
m.to_csv(R / "stats4/compare_k72_primary.csv", index=False)
