#!/usr/bin/env python3
"""K72b: CTU-13 beacon features before (s09.k69.parquet: internal 147.32/16 destinations counted as external) and after
the fix (s09.parquet). Usage: .venv/bin/python -I scripts/compare_ctu13_beacon.py [s09]"""
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
day = sys.argv[1] if len(sys.argv) > 1 else "s09"
B = ROOT / "features/beacon/ctu-13/zeek"
old, new = pd.read_parquet(B / f"{day}.k69.parquet"), pd.read_parquet(B / f"{day}.parquet")
cols = [c for c in old.columns if c.startswith("b_ext_")]
m = old.merge(new, on=["m_host", "m_end"], how="outer", suffixes=("_old", "_new"), indicator=True)
print(m["_merge"].value_counts().to_string())
for c in ("b_ext_persist", "b_ext_n_persist", "b_ext_n_persist_rare"):
    a, b = m[f"{c}_old"].fillna(0), m[f"{c}_new"].fillna(0)
    print(f"{c:<22} changed host-minutes {int((a != b).sum()):>8} of {len(m)}; mean old {a.mean():.4f} new {b.mean():.4f}")
rep = json.loads((ROOT / "labels/ctu13" / f"{day}_report.json").read_text())
bots = [k for k in (rep.get("bots") or rep.get("bot_ips") or {})] if isinstance(rep.get("bots") or rep.get("bot_ips"), (dict, list)) else []
if isinstance(rep.get("bots"), list) and rep["bots"] and isinstance(rep["bots"][0], dict):
    bots = [b.get("ip") or b.get("host") for b in rep["bots"]]
print(f"bots found in report: {len(bots)}")
g = m.assign(rare_old=m["b_ext_n_persist_rare_old"].fillna(0), rare_new=m["b_ext_n_persist_rare_new"].fillna(0),
             per_old=m["b_ext_persist_old"].fillna(0), per_new=m["b_ext_persist_new"].fillna(0))
g["is_bot"] = g["m_host"].isin(bots)
print(g.groupby("is_bot")[["rare_old", "rare_new", "per_old", "per_new"]].mean().round(4).to_string())
top = g.groupby("m_host")[["rare_old", "rare_new"]].mean().assign(d=lambda x: x["rare_old"] - x["rare_new"]).sort_values("d", ascending=False)
print("hosts with the largest drop in persistent-rare count:\n" + top.head(10).round(3).to_string())
