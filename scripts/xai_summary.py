#!/usr/bin/env python3
"""AS5 özeti (K57): xai.parquet'lerden küresel öznitelik önemi, öznitelik aileleri ve tohumlar arası kararlılık.

- Örnek başına katkılar normalize edilir (toplam 1); küresel önem = alarm kümesinde ve saldırı kümesinde ortalama.
- Öznitelik aileleri: hacim/bağlantı, hedef çeşitliliği/yenilik, beacon (K24r), DNS, TLS, TCP durum/history, süre,
  kategorik (servis/protokol/uygulama), eksiklik/varlık göstergeleri, diğer.
- Kararlılık (plan §8.4): aynı yapılandırmanın tohumları arasında küresel önem vektörlerinin Spearman korelasyonu ve
  aynı saldırı örneklerinde (sabit örneklem) ilk-5 öznitelik kümelerinin Jaccard benzerliği.
Kullanım: .venv/bin/python -I scripts/xai_summary.py   Çıktı: /data/results/xai/{xai_global,xai_family,xai_stability}.csv
"""
import glob
import itertools
import json
import os
import pathlib
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
FAM = [("eksiklik/varlık", r"(__isna|__present)$"), ("beacon", r"^b_"), ("dns", r"dns"), ("tls", r"(ssl|tls|sni)"),
       ("hedef çeşitliliği/yenilik", r"(distinct|new_dst|entropy|svc_)"), ("tcp durum/history", r"(_h_|conn_state|noreply|flags|syn|fin|rst|psh|ack|urg|cwr|ece)"),
       ("süre", r"(dur|duration|_ms$|iat)"), ("kategorik", r"^c_"), ("hacim/bağlantı", r"(bytes|pkts|packets|_n$|_n_|out_n|in_n|asym|ratio|size)")]


def family(name):
    for f, pat in FAM:
        if re.search(pat, name):
            return f
    return "diğer"


def load():
    out = []
    for p in sorted(glob.glob(str(ROOT / "results/runs/*_xai/xai.parquet"))):
        rd = pathlib.Path(p).parent
        c = json.loads((rd / "config.json").read_text())
        x = pd.read_parquet(p)
        cols = [k for k in x.columns if k.startswith("x__")]
        A = np.abs(x[cols].to_numpy(float))
        A = A / np.maximum(A.sum(1, keepdims=True), 1e-12)
        out.append(dict(run=rd.name, kat=c["fold"], cfg=f"{c['sensor'][:2]}|{c['context'][:4]}|{c['det']}", seed=c["seed"],
                        names=[k[3:] for k in cols], A=A, meta=x[["day", "row", "cls", "set"]].reset_index(drop=True)))
    return out


def main():
    R = load()
    od = ROOT / "results/xai"
    od.mkdir(parents=True, exist_ok=True)
    print(f"{len(R)} XAI koşusu")
    glob_rows, fam_rows, stab_rows = [], [], []
    for r in R:
        for kume, m in (("alarm", r["meta"]["set"].str.contains("alarm")), ("saldırı", r["meta"]["set"].str.contains("attack"))):
            if not m.any():
                continue
            g = r["A"][m.to_numpy()].mean(0)
            for n, v in zip(r["names"], g):
                glob_rows.append(dict(kat=r["kat"], cfg=r["cfg"], seed=r["seed"], kume=kume, feature=n, imp=float(v), family=family(n)))
    G = pd.DataFrame(glob_rows)
    G.to_csv(od / "xai_global.csv", index=False)
    F = G.groupby(["kat", "cfg", "kume", "seed", "family"])["imp"].sum().groupby(["kat", "cfg", "kume", "family"]).mean().reset_index()
    F.to_csv(od / "xai_family.csv", index=False)
    by = {}
    for r in R:
        by.setdefault((r["kat"], r["cfg"]), []).append(r)
    for (kat, cfg), rs in by.items():
        if len(rs) < 2:
            continue
        sp, jac = [], []
        for a, b in itertools.combinations(rs, 2):
            ga = G[(G.kat == kat) & (G.cfg == cfg) & (G.seed == a["seed"]) & (G.kume == "alarm")].set_index("feature")["imp"]
            gb = G[(G.kat == kat) & (G.cfg == cfg) & (G.seed == b["seed"]) & (G.kume == "alarm")].set_index("feature")["imp"]
            common = ga.index.intersection(gb.index)
            if len(common) > 2:
                sp.append(spearmanr(ga[common], gb[common]).correlation)
            ka = a["meta"].assign(i=range(len(a["meta"])))
            kb = b["meta"].assign(i=range(len(b["meta"])))
            mm = ka[ka["set"].str.contains("attack")].merge(kb[kb["set"].str.contains("attack")], on=["day", "row"])
            if len(mm) and a["names"] == b["names"]:
                ta = np.argsort(-a["A"][mm["i_x"].to_numpy()], 1)[:, :5]
                tb = np.argsort(-b["A"][mm["i_y"].to_numpy()], 1)[:, :5]
                jac.append(float(np.mean([len(set(x) & set(y)) / len(set(x) | set(y)) for x, y in zip(ta, tb)])))
        stab_rows.append(dict(kat=kat, cfg=cfg, n_seed=len(rs), spearman_global=float(np.nanmean(sp)) if sp else np.nan,
                              jaccard_top5_attack=float(np.mean(jac)) if jac else np.nan))
    S = pd.DataFrame(stab_rows)
    S.to_csv(od / "xai_stability.csv", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 300)
    print("\n== Kararlılık (tohumlar arası) ==")
    print(S.round(3).to_string(index=False) if len(S) else "yok")
    print("\n== Öznitelik aileleri, alarm kümesi (pay; tohum ortalaması) ==")
    w = F[F.kume == "alarm"].pivot_table(index=["kat", "cfg"], columns="family", values="imp").round(2)
    print(w.to_string())
    print("\n== İlk 5 öznitelik, alarm kümesi (tohum ortalaması) ==")
    t = G[G.kume == "alarm"].groupby(["kat", "cfg", "feature"])["imp"].mean().reset_index()
    for (kat, cfg), g in t.groupby(["kat", "cfg"]):
        top = g.nlargest(5, "imp")
        print(f"{kat:6} {cfg:14} " + "; ".join(f"{f} {v:.2f}" for f, v in zip(top["feature"], top["imp"])))
    print(f"\nDosyalar: {od}")


if __name__ == "__main__":
    main()
