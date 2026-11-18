#!/usr/bin/env python3
"""K63: epizod manifestosu (makale eki). Bütün epizodlar, günü, ailesi, öznesi, süresi, kampanyası ve ana analizdeki rolü:
test (ana katların test günü) | eğitim günü (değerlendirilmez; 2018 Çar yalnız LODO testinde). 37 → 34 farkını belgeler.
Kullanım: .venv/bin/python -I scripts/episode_manifest.py   Çıktı: /data/results/stats3/episode_manifest.csv + özet
"""
import os
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from evaluate_runs import TEST_DAYS  # noqa: E402

MAIN = {"cic2017": ["f17"], "cic2018": ["fold1", "fold2"]}


def key(ds, day):
    return day.split("-")[0].lower() if ds == "cic2017" else day


def main():
    out = []
    for ds, folds in MAIN.items():
        e = pd.read_parquet(ROOT / f"labels/episodes/episodes_{ds}_d900.parquet")
        test = {key(ds, d) for f in folds for d in TEST_DAYS[(ds, f)]}
        lodo = {key(ds, d) for d in TEST_DAYS.get((ds, "lodo"), [])} if ds == "cic2018" else set()
        e = e.assign(ds=ds, campaign=e["day"].astype(str) + "|" + e["group"].astype(str),
                     dur_min=(e["end"] - e["start"]) / 60.0,
                     rol=e["day"].map(lambda d: "test" if d in test else ("eğitim günü (LODO testi)" if d in lodo else "eğitim günü")))
        out.append(e)
    M = pd.concat(out, ignore_index=True)
    od = ROOT / "results/stats3"
    od.mkdir(parents=True, exist_ok=True)
    cols = [c for c in ("ds", "day", "group", "subject", "episode", "start", "end", "dur_min", "campaign", "rol") if c in M.columns]
    M[cols].to_csv(od / "episode_manifest.csv", index=False)
    pd.set_option("display.width", 200)
    print(M.groupby(["ds", "rol"]).size().rename("epizod").to_string())
    print()
    print(M.groupby(["ds", "day", "group", "rol"]).agg(epizod=("subject", "size"), kurban=("subject", "nunique"),
                                                      süre_dk_medyan=("dur_min", "median")).round(1).to_string())
    print(f"\nKampanya (test): {M.loc[M['rol'] == 'test', 'campaign'].nunique()}; dosya: {od / 'episode_manifest.csv'}")


if __name__ == "__main__":
    main()
