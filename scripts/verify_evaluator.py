#!/usr/bin/env python3
"""Plan §11.2: değerlendiricinin GERÇEK doğrulama skorları üzerinde sınanması (test skorlarına dokunmaz).

Her seçilen koşuda yalnızca scores_val.parquet + report.json (eşikler) okunur. Doğrulama dilimi saldırısızdır; üzerine
rastgele YAPAY epizodlar (özne + 0–3 karşı taraf, rastgele temas aralıkları) yerleştirilir ve src/yltez/evaluate.py'nin
çıktıları, ayrı yazılmış basit bir REFERANS uygulamayla (döngü + ikili arama) karşılaştırılır:
  C1 eşik: gerçekleşen alarm olayı/saat <= B ve bir alt skorda > B (en küçük uygun eşik)
  C2 alarm olayları (bekleme süresi) == referans
  C3 TTD (ilk eşik aşımı; temas ve geniş kip) == referans
  C4 operasyonel TTD == referans ve >= ilk eşik aşımı TTD'si
  C5 bütçe monotonluğu: TTD(B=20) <= TTD(B=5) <= TTD(B=1)
  C6 olay sınıfları (true/ignore/false) == referans
  C7 RMST ve ufuk içi tespit oranı == referans formül
  C8 şans kontrolü: yapay epizodlar saldırısız veride rastgele olduğundan gözlenen tespit oranı şans ortalamasıyla uyumlu
Kullanım: .venv/bin/python -I scripts/verify_evaluator.py [--pattern '*_s11_main'] [--episodes 300] [--n-chance 100]
Çıktı: /data/results/eval_verify/verify.json + ekrana özet; herhangi bir kontrol başarısızsa çıkış kodu 1.
"""
import argparse
import bisect
import glob
import json
import math
import os
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from yltez.evaluate import (GRACE, alarm_events, alarm_hits, calibrate_threshold, chance_detection,  # noqa: E402,F401
                            classify_events, detection_rate_within, events_per_hour, rmst, ttd_table, val_hours)

IGNORE = {"attempted", "background", "unmatched", "uncertain"}
REFR = 300.0


# ---------------- referans uygulama (evaluate.py'den bağımsız) ----------------
def ref_hits(inst, thr):
    """host -> sıralı alarm anları (skor >= eşik; iki iç uç da)."""
    d = {}
    inst = inst[inst["score"].to_numpy() >= thr]
    for t, h1, h2, s in zip(inst["t"].to_numpy(), inst["h1"].to_numpy(), inst["h2"].to_numpy(), inst["score"].to_numpy()):
        if not (s >= thr):
            continue
        for h in (h1, h2):
            if h is not None and not (isinstance(h, float) and math.isnan(h)):
                d.setdefault(h, []).append(float(t))
    for h in d:
        d[h].sort()
    return d


def ref_events(inst, thr):
    """host başına açgözlü bekleme süresi: (host, t, cls) listesi."""
    rows = []
    inst = inst[inst["score"].to_numpy() >= thr]
    for t, h1, h2, s, c in zip(inst["t"].to_numpy(), inst["h1"].to_numpy(), inst["h2"].to_numpy(), inst["score"].to_numpy(),
                               inst["cls"].to_numpy()):
        if s >= thr:
            for h in (h1, h2):
                if h is not None and not (isinstance(h, float) and math.isnan(h)):
                    rows.append((h, float(t), c))
    rows.sort(key=lambda r: (str(r[0]), r[1]))
    out, last = [], {}
    for h, t, c in rows:
        if h not in last or t - last[h] >= REFR:
            out.append((h, t, c))
            last[h] = t
    return out


def ref_windows(ep, mode):
    if mode == "wide":
        return [(h, ep["t0"], ep["t_end"] + GRACE) for h in ep["hosts"]]
    return [(h, max(a, ep["t0"]), b + GRACE) for h, (a, b) in ep["contacts"].items()]


def ref_ttd(ep, hitmap, mode):
    best = math.inf
    for h, lo, hi in ref_windows(ep, mode):
        ts = hitmap.get(h, [])
        i = bisect.bisect_left(ts, lo)
        if i < len(ts) and ts[i] <= hi:
            best = min(best, ts[i])
    return best - ep["t0"] if best < math.inf else math.inf


def ref_classes(events, eps):
    out = []
    wins = [w for _, ep in eps.iterrows() for w in ref_windows(ep, "contact")]
    for h, t, c in events:
        k = "false"
        if c in IGNORE:
            k = "ignore"
        if c == "attack":
            k = "true"
        if any(h == wh and lo <= t <= hi for wh, lo, hi in wins):
            k = "true"
        out.append(k)
    return out


# ---------------- yapay epizodlar ----------------
def make_episodes(inst, n, rng):
    hosts = pd.unique(pd.concat([inst["h1"], inst["h2"].dropna()]))
    hosts = [h for h in hosts if h is not None]
    tmin, tmax = float(inst["t"].min()), float(inst["t"].max())
    eps = []
    for k in range(n):
        dur = float(np.exp(rng.uniform(np.log(30), np.log(7200))))
        t0 = float(rng.uniform(tmin, max(tmin + 1, tmax - dur)))
        te = t0 + dur
        subj = hosts[rng.integers(len(hosts))]
        cps = {}
        for h in rng.choice(hosts, size=min(len(hosts), int(rng.integers(0, 4))), replace=False):
            if h == subj:
                continue
            a = float(rng.uniform(t0, te))
            cps[h] = (a, float(rng.uniform(a, te)))
        eps.append(dict(ep_id=f"syn{k}", t0=t0, t_end=te, hosts={subj} | set(cps), contacts={subj: (t0, te), **cps}))
    return pd.DataFrame(eps)


def same(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    with np.errstate(invalid="ignore"):
        return bool(np.all((np.isinf(a) & np.isinf(b)) | (np.abs(a - b) < 1e-6)))


def ref_support(v, context, W, block=1800.0, gap=3600.0):
    """K73 için bağımsız referans: gün içinde > gap boşlukla ayrılan bloklar; gözlenen süresi yarım bloktan kısa olanlar
    (blok ızgarası öncesi kırıntı) hem kayıtlardan hem süreden çıkarılır. yltez.evaluate.validation_support'u kullanmaz."""
    per = block - (W if context == "window" else 0.0)
    keep, n = [], 0
    for _, g in v.groupby("day" if "day" in v.columns else np.zeros(len(v))):
        g = g.sort_values("t", kind="mergesort")
        t = g["t"].to_numpy(float)
        start = 0
        for i in range(1, len(t) + 1):
            if i == len(t) or t[i] - t[i - 1] > gap:
                if t[i - 1] - t[start] >= 0.5 * per:
                    keep.extend(g.index[start:i])
                    n += 1
                start = i
    return v.loc[sorted(keep)], n * per / 3600.0


def check_run(rd, n_eps, n_chance, seed):
    rep = json.loads((rd / "report.json").read_text())
    v = pd.read_parquet(rd / "scores_val.parquet")
    # scores_test.parquet bu betikte hiçbir koşulda açılmaz (plan §11.5)
    v = v.reset_index(drop=True)
    v["h2"] = v["h2"].where(v["h2"].notna(), None)
    res, ok = {}, True
    fin = np.isfinite(v["score"].to_numpy())
    res["nonfinite_scores"] = int((~fin).sum())
    v = v[fin].reset_index(drop=True)
    cfg = json.loads((rd / "config.json").read_text())
    rc = rd / "recal.json"
    if rc.exists():  # K55: düzeltilmiş eşikler ve süre
        rr = json.loads(rc.read_text())
        rep["thresholds"], rep["val_hours"] = rr["thresholds"], rr["val_hours"]
    thr = {float(b): float(t) for b, t in rep["thresholds"].items()}
    hours = float(rep["val_hours"])
    # C0 (K55/K73): kullanılan doğrulama süresi = BAĞIMSIZ referans destekten blok tabanlı süre
    vs, ref_h = ref_support(v, cfg["context"], float(cfg.get("W", 300)))
    res["C0_val_hours"] = abs(hours - ref_h) < 1e-6
    # C1 (K73): eşik, süreyle AYNI destekteki kayıtlar üzerinde saatte B olay veren en küçük skor
    c1 = []
    scores = np.unique(vs["score"].to_numpy())
    for B, t in thr.items():
        eph = events_per_hour(vs, t, hours, REFR)
        lower = scores[scores < t]
        eph_lo = events_per_hour(vs, float(lower.max()), hours, REFR) if len(lower) else math.inf
        c1.append(eph <= B + 1e-9 and eph_lo > B)
    res["C1_calibration"] = all(c1)
    # C2
    t5 = thr[5.0]
    ev = alarm_events(v, t5, REFR)
    rev = ref_events(v, t5)
    res["C2_events"] = sorted(zip(ev["host"].astype(str), ev["t"].astype(float))) == sorted((str(h), t) for h, t, _ in rev)
    # epizodlar
    rng = np.random.default_rng(seed)
    eps = make_episodes(v, n_eps, rng)
    # C3, C4, C5
    c3 = c4 = c5 = True
    ttd_by_B = {}
    for B, t in thr.items():
        hm = ref_hits(v, t)
        for mode in ("contact", "wide"):
            tt = ttd_table(eps, alarm_hits(v, t), mode=mode)
            ref = [ref_ttd(ep, hm, mode) for _, ep in eps.iterrows()]
            c3 &= same(tt["ttd"], ref) and list(tt["detected"]) == [not math.isinf(r) for r in ref]
            if mode == "contact":
                ttd_by_B[B] = np.asarray(ref, float)
        evB = alarm_events(v, t, REFR)
        op = ttd_table(eps, evB)
        rem = {}
        for h, tt_, _ in ref_events(v, t):
            rem.setdefault(h, []).append(tt_)
        refop = [ref_ttd(ep, {h: sorted(x) for h, x in rem.items()}, "contact") for _, ep in eps.iterrows()]
        c4 &= same(op["ttd"], refop) and bool(np.all(np.asarray(refop) >= ttd_by_B[B] - 1e-6))
    c5 = bool(np.all(ttd_by_B[20.0] <= ttd_by_B[5.0] + 1e-6) and np.all(ttd_by_B[5.0] <= ttd_by_B[1.0] + 1e-6))
    res.update(C3_ttd=bool(c3), C4_oper=bool(c4), C5_monotone=c5)
    # C6
    if len(ev):
        mine = sorted(zip(ev["host"].astype(str), ev["t"].astype(float), classify_events(ev, eps)))
        ref = sorted((str(h), t, k) for (h, t, _), k in zip(rev, ref_classes(rev, eps)))
        res["C6_classes"] = mine == ref
    else:
        res["C6_classes"] = True
    # C7
    d5 = ~np.isinf(ttd_by_B[5.0])
    tt5 = ttd_by_B[5.0]
    c7 = abs(rmst(tt5, d5, 3600) - float(np.mean(np.where(d5, np.minimum(tt5, 3600), 3600)))) < 1e-6
    c7 &= abs(detection_rate_within(tt5, d5, 900) - float(np.mean(d5 & (tt5 <= 900)))) < 1e-9
    res["C7_rmst"] = bool(c7)
    # C8 (istatistiksel)
    vb = v.copy()
    bounds = {d: (float(g.min()), float(g.max())) for d, g in vb.groupby("day")["t"]}
    ch = chance_detection(alarm_hits(vb, t5), eps, bounds, horizons=(3600,), n=n_chance, seed=seed)
    obs = float(d5.mean())
    se = math.sqrt(max(obs * (1 - obs), 0.01) / len(eps))
    res["C8_chance"] = dict(observed=obs, chance_mean=ch["det_rate"]["mean"], tol=4 * se + 0.03,
                            ok=abs(obs - ch["det_rate"]["mean"]) <= 4 * se + 0.03)
    for k, x in res.items():
        if k.startswith("C") and (x is False or (isinstance(x, dict) and not x["ok"])):
            ok = False
    res["n_val"] = int(len(v))
    res["det_rate_B5_random_episodes"] = obs
    return ok, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="*_s11_main")
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--n-chance", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    runs = sorted(pathlib.Path(p) for p in glob.glob(str(ROOT / "results/runs" / a.pattern)))
    runs = [r for r in runs if (r / "scores_val.parquet").exists()]
    out, n_bad = {}, 0
    print(f"{len(runs)} koşu; yapay epizod {a.episodes}/koşu; şans tekrarı {a.n_chance}")
    for rd in runs:
        try:
            ok, res = check_run(rd, a.episodes, a.n_chance, a.seed)
        except Exception as e:  # noqa: BLE001
            ok, res = False, dict(error=repr(e))
        out[rd.name] = dict(ok=ok, **res)
        n_bad += not ok
        flags = " ".join(f"{k.split('_')[0]}{'✓' if (v is True or (isinstance(v, dict) and v.get('ok'))) else '✗'}"
                         for k, v in res.items() if k.startswith("C"))
        extra = f" obs={res['C8_chance']['observed']:.2f} şans={res['C8_chance']['chance_mean']:.2f}" if "C8_chance" in res else res.get("error", "")
        print(f"{'OK  ' if ok else 'HATA'} {rd.name:<46} {flags}{extra}")
    od = ROOT / "results/eval_verify"
    od.mkdir(parents=True, exist_ok=True)
    (od / "verify.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    print(f"\nSONUÇ: {len(runs) - n_bad}/{len(runs)} koşu bütün kontrollerden geçti -> {od / 'verify.json'}")
    return 0 if n_bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
