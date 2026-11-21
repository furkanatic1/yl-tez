#!/usr/bin/env python3
"""AS5 vaka örnekleri (makale/tez tablosu): bir saldırı ailesindeki en yüksek skorlu alarmın açıklaması, analist gözüyle.

Seçim: koşunun xai.parquet'inde B=5 eşiğini aşan ve verilen ailenin bir epizoduna (özne ya da iç karşı taraf, epizod süresi)
düşen saldırı örnekleri arasından en yüksek skorlu olan. Çıktı: en katkılı k öznitelik; katkı payı; ham değer;
o günün bütün test örnekleri içindeki yüzdelik (etiket kullanılmaz) ve günün medyanı.
Kullanım: .venv/bin/python -I scripts/xai_case.py <run_id> <aile> [--k 5]
  ör. cic2018_fold2_zeek_W300_ae_s11_xai Botnet ; cic2017_f17_zeek_W300_ecod_s11_xai "Web Attack - SQL Injection"
"""
import argparse
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from yltez.episodes_hosts import episodes_with_hosts  # noqa: E402
import train_detect as td  # noqa: E402  (load_day: eğitimdeki satır sırası ve öznitelikler)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    ap.add_argument("group")
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()
    rd = ROOT / "results/runs" / a.run_id
    cfg = json.loads((rd / "config.json").read_text())
    rep = json.loads((rd / "report.json").read_text())
    x = pd.read_parquet(rd / "xai.parquet")
    thr = float(rep["thresholds"]["5.0"])
    days = sorted(x["day"].unique())
    eps = episodes_with_hosts(cfg["ds"], days)
    eps = eps[eps["group"] == a.group]
    if not len(eps):
        sys.exit(f"'{a.group}' ailesinde epizod yok; aileler: {sorted(episodes_with_hosts(cfg['ds'], days)['group'].unique())}")
    cand = x[(x["cls"] == "attack") & (x["score"] >= thr)].copy()
    ok = np.zeros(len(cand), dtype=bool)
    for e in eps.itertuples():
        hosts = set(e.hosts)
        ok |= (cand["day"].to_numpy() == e.day) & cand["h1"].isin(hosts).to_numpy() & \
              (cand["t"].to_numpy() >= e.t0) & (cand["t"].to_numpy() <= e.t_end + 360)
    cand = cand[ok]
    if not len(cand):
        sys.exit("bu ailede B=5 eşiğini aşan açıklanmış saldırı örneği yok")
    r = cand.sort_values("score", ascending=False).iloc[0]
    ns = argparse.Namespace(ds=cfg["ds"], fold=cfg["fold"], sensor=cfg["sensor"], context=cfg["context"], W=cfg.get("W", 300),
                            beacon=cfg.get("beacon", "ext"), dport=cfg.get("dport", False))
    meta, feats = td.load_day(ns, r["day"])
    cols = [c for c in x.columns if c.startswith("x__")]
    c = np.abs(r[cols].to_numpy(float))
    share = c / max(c.sum(), 1e-12)
    top = np.argsort(-share)[:a.k]
    print(f"Koşu: {a.run_id} | aile: {a.group} | host {r['h1']} | {pd.to_datetime(r['t'], unit='s')} UTC | skor {r['score']:.4g} "
          f"(eşik B=5: {thr:.4g}) | adayların sayısı {len(cand)}")
    if "fd_top3" in r:
        print(f"Silme testi: en katkılı 3 öznitelik medyana çekilince skor {r['fd_top3']:.4g}, rastgele 3: {r['fd_rnd3']:.4g}")
    print("| öznitelik | katkı payı | değer | günün yüzdeliği | günün medyanı |")
    print("|---|---|---|---|---|")
    for j in top:
        name = cols[j][3:]
        base = name.split("__")[0]
        if base in feats.columns and pd.api.types.is_numeric_dtype(feats[base]):
            col = feats[base].astype(float)
            v = float(col.iloc[int(r["row"])])
            ok = col.dropna()  # yüzdelik ve medyan yalnız tanımlı değerlerde (ör. beacon öznitelikleri çoğu pencerede boş)
            pct = float((ok < v).mean() * 100 + (ok == v).mean() * 50) if np.isfinite(v) and len(ok) else np.nan
            nan = f" (boş %{col.isna().mean() * 100:.0f})" if col.isna().any() else ""
            print(f"| {name} | {share[j]:.2f} | {v:.4g} | {pct:.1f}{nan} | {float(ok.median()) if len(ok) else float('nan'):.4g} |")
        else:
            print(f"| {name} | {share[j]:.2f} | (dönüştürülmüş/kategorik) | | |")


if __name__ == "__main__":
    main()
