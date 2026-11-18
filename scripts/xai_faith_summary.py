#!/usr/bin/env python3
"""AS5 açıklama sadakati özeti (K61; silme testi, `yltez.xai_faith`). Kaynak: *_xaif koşularının xai.parquet'i.

Örnek başına: en katkılı k öznitelik eğitim medyanına çekildiğinde skor (top_k) ↔ rastgele k (rnd_k, 5 çekiliş ort.).
  win_k     : top_k < rnd_k olan örnek oranı (0,5 = açıklama rastgeleden iyi değil; 1 = her örnekte daha iyi)
  flip_top_k: alarm kümesinde top_k silinince skorun B=5 eşiğinin altına düştüğü oran ("alarmı açıklayan k öznitelik")
  flip_rnd_k: aynı, rastgele k (çekiliş ortalaması)
Kümeler: alarm (B=5 eşiğini aşan en yüksek 1000; ayrıca saldırı örneği olan / olmayan alarmlar, K63) ve saldırı (sabit 1000 saldırı örneği).
Kullanım: .venv/bin/python -I scripts/xai_faith_summary.py   Çıktı: /data/results/xai/xai_faith.csv
"""
import glob
import json
import os
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
KS = (1, 3, 5)


def main():
    rows = []
    for p in sorted(glob.glob(str(ROOT / "results/runs/*_xaif/xai.parquet"))):
        rd = pathlib.Path(p).parent
        c = json.loads((rd / "config.json").read_text())
        x = pd.read_parquet(p)
        if "fd_s0" not in x:
            continue
        al, at = x["set"].str.contains("alarm"), x["cls"].eq("attack")
        for kume, m in (("alarm", al), ("alarm·saldırı (TP)", al & at), ("alarm·diğer (FP/ignore)", al & ~at),
                        ("saldırı", x["set"].str.contains("attack"))):
            g = x[m]
            if not len(g):
                continue
            r = dict(kat=c["fold"], cfg=f"{c['sensor'][:2]}|{c['context'][:4]}|{c['det']}", küme=kume, n=len(g))
            for k in KS:
                if f"fd_top{k}" not in g:
                    continue
                r[f"win{k}"] = float((g[f"fd_top{k}"] < g[f"fd_rnd{k}"]).mean())
                if kume.startswith("alarm"):
                    r[f"flip_top{k}"] = float((g[f"fd_top{k}"] < g["thr5"]).mean())
                    r[f"flip_rnd{k}"] = float(g[f"fd_rndflip{k}"].mean())
            rows.append(r)
    od = ROOT / "results/xai"
    od.mkdir(parents=True, exist_ok=True)
    if not rows:
        print("xaif koşusu yok")
        return
    D = pd.DataFrame(rows).sort_values(["küme", "kat", "cfg"])
    D.to_csv(od / "xai_faith.csv", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 300)
    for kume, g in D.groupby("küme", sort=False):
        print(f"\n== Silme testi, {kume} kümesi (win: 0,5 = rastgele düzeyi) ==")
        print(g.drop(columns="küme").dropna(axis=1, how="all").round(2).to_string(index=False))
    print(f"\nDosya: {od / 'xai_faith.csv'}")


if __name__ == "__main__":
    main()
