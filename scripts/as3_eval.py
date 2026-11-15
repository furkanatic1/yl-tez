#!/usr/bin/env python3
"""AS3 / H3 (plan §1, §9: betimsel; birim gün): AYNI skorlar iki etiket setiyle değerlendirilir (sadece 2017, K18).

  düzeltilmiş : CNS2022 (ana değerlendirmeyle aynı: örnek sınıfları + episodes_with_hosts)
  orijinal    : CIC orijinal etiketleri (labels/transfer/cic-ids2017/<sensör>_cicorig; K20r aktarımı)
                örnek sınıfı: attack | benign | (unmatched, uncertain -> ignore); attempted yok
                pencere örneği: host'un (E−W, E] aralığında dışa verilen orijinal-saldırı akışı varsa attack
                epizodlar: orijinal-saldırı Zeek akışlarından, ana tanımla aynı (özne kuralı, Δ = 900 sn, temas aralıkları)
Eşikler: recal.json (K55), B ∈ {1, 5, 20}. TTD: ilk eşik aşımı, temas alanı (K43, K45, K46).
Ayrıca H3'ün özel iddiası: orijinal etikette "yanlış" sayılıp düzeltilmiş etikette "doğru" olan alarm olayları
(özellikle 2017 Infiltration iç taraması) sayılır.
Kullanım: .venv/bin/python -u -I scripts/as3_eval.py ['cic2017_*_main']
Çıktı: /data/results/as3/{as3_runs.csv, episodes_orig.parquet} + ekrana yapılandırma tablosu.
"""
import glob
import ipaddress
import json
import os
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from yltez.evaluate import GRACE, alarm_events, alarm_hits, classify_events, rmst, ttd_table  # noqa: E402
from yltez.episodes_hosts import episodes_with_hosts  # noqa: E402
from evaluate_runs import TEST_DAYS, test_hours  # noqa: E402

DAYS = TEST_DAYS[("cic2017", "f17")]
NET = ipaddress.ip_network("192.168.10.0/24")
NAT = {"172.16.0.1"}
SUBJ_SRC = ("Infiltration", "Bot")
DELTA = 900.0
IGN = {"attempted", "background", "unmatched", "uncertain"}


def is_attacker(ip):
    try:
        return ip in NAT or not ipaddress.ip_address(ip).is_private
    except ValueError:
        return False


def is_internal(ip):
    try:
        a = ipaddress.ip_address(ip)
        return a.version == 4 and a in NET
    except ValueError:
        return False


def group_of(fam):
    fam = str(fam)
    for g in SUBJ_SRC:
        if fam.startswith(g):
            return g
    return fam


def orig_labels(sensor, day):
    t = pd.read_parquet(ROOT / f"labels/transfer/cic-ids2017/{sensor}_cicorig/{day}.parquet", columns=["sid", "cls", "family"])
    return t.set_index("sid")


def flow_table(sensor, day):
    f = pq.read_table(ROOT / f"features/flow/cic-ids2017/{sensor}/{day}.parquet",
                      columns=["m_sid", "m_kind", "m_keep", "m_cls", "m_a", "m_b", "m_t_start", "m_t_last", "m_t_export"]).to_pandas()
    lab = orig_labels(sensor, day)
    f["o_cls"] = lab["cls"].reindex(f["m_sid"]).to_numpy()
    f["o_fam"] = lab["family"].reindex(f["m_sid"]).to_numpy()
    f["o_cls"] = f["o_cls"].fillna("unmatched")
    return f


def episodes_orig():
    """Orijinal etiketli Zeek akışlarından epizodlar (episodes.py + episodes_with_hosts ile aynı tanım)."""
    rows = []
    for day in DAYS:
        f = flow_table("zeek", day)
        a = f[(f["m_kind"] == "final") & f["m_keep"] & (f["o_cls"] == "attack")].copy()
        if a.empty:
            continue
        a["group"] = a["o_fam"].map(group_of)
        att_a, att_b = a["m_a"].map(is_attacker), a["m_b"].map(is_attacker)
        gsrc = a["group"].isin(SUBJ_SRC)
        vic = set((a["group"] + "|" + np.where(att_a, a["m_b"], a["m_a"]))[gsrc & (att_a != att_b)])
        ka, kb = a["group"] + "|" + a["m_a"], a["group"] + "|" + a["m_b"]
        a_is_subj = np.where(gsrc, ka.isin(vic) | (~kb.isin(vic) & ~att_a), False)
        a["subject"] = np.where(a_is_subj, a["m_a"], a["m_b"])
        a["other"] = np.where(a_is_subj, a["m_b"], a["m_a"])
        a = a.sort_values(["group", "subject", "m_t_start"])
        prev = a.groupby(["group", "subject"])["m_t_last"].transform(lambda s: s.cummax().shift())
        a["ep"] = (prev.isna() | (a["m_t_start"] - prev > DELTA)).astype(int).groupby([a["group"], a["subject"]]).cumsum()
        for (g, subj, ep), e in a.groupby(["group", "subject", "ep"]):
            t0, te = float(e["m_t_start"].min()), float(e["m_t_last"].max())
            contacts = {subj: (t0, te)}
            cp = e[e["other"].map(is_internal)].groupby("other").agg(lo=("m_t_start", "min"), hi=("m_t_last", "max"))
            contacts.update({h: (float(r.lo), float(r.hi)) for h, r in cp.iterrows()})
            rows.append(dict(ep_id=f"orig|{day}|{g}|{subj}|{ep}", day=day, group=g, subject=subj, t0=t0, t_end=te,
                             hosts=set(contacts), n_hosts=len(contacts), contacts=contacts, n_flows=int(len(e))))
    return pd.DataFrame(rows)


def window_attack(sensor, day, W, hosts_t):
    """Pencere (host, E) için orijinal-saldırı akışı (E−W, E] aralığında dışa verildi mi."""
    f = flow_table(sensor, day)
    f = f[(f["m_kind"] == "final") & f["m_keep"] & (f["o_cls"] == "attack")]
    b = np.ceil(f["m_t_export"].to_numpy(float) / 60.0) * 60.0
    by = {}
    for col in ("m_a", "m_b"):
        for h, t in zip(f[col].to_numpy(), b):
            if is_internal(h):
                by.setdefault(h, []).append(t)
    by = {h: np.sort(np.array(v)) for h, v in by.items()}
    out = np.zeros(len(hosts_t), dtype=bool)
    for i, (h, e) in enumerate(hosts_t):
        ts = by.get(h)
        if ts is not None:
            k = np.searchsorted(ts, e - W, side="right")
            out[i] = k < len(ts) and ts[k] <= e
    return out


def orig_instance_cls(sc, cfg):
    cls = np.full(len(sc), "benign", dtype=object)
    for day, g in sc.groupby("day"):
        if cfg["context"] == "flow":
            f = pq.read_table(ROOT / f"features/flow/cic-ids2017/{cfg['sensor']}/{day}.parquet", columns=["m_sid"]).to_pandas()
            sid = f["m_sid"].to_numpy()[g["row"].to_numpy()]
            lab = orig_labels(cfg["sensor"], day)["cls"].reindex(sid).fillna("unmatched").to_numpy()
            lab = np.where(np.isin(lab, ["attack", "benign"]), lab, "uncertain")
            cls[g.index] = lab
        else:
            att = window_attack(cfg["sensor"], day, float(cfg.get("W", 300)), list(zip(g["h1"], g["t"].astype(float))))
            cls[g.index] = np.where(att, "attack", "benign")
    return cls


def metrics(sc, eps, thr, hours, refr):
    ev = alarm_events(sc, thr, refr)
    kinds = classify_events(ev, eps).to_numpy() if len(ev) else np.array([], dtype=object)
    tt = ttd_table(eps, alarm_hits(sc, thr)) if len(eps) else pd.DataFrame(columns=["detected", "ttd"])
    d = tt["detected"].to_numpy(bool)
    m = np.isin(sc["cls"].to_numpy(), ["attack", "benign"])
    y = sc["cls"].to_numpy()[m] == "attack"
    s = sc["score"].to_numpy()[m]
    out = dict(fa_per_hour=float((kinds == "false").sum() / hours), true_events=int((kinds == "true").sum()),
               n_ep=int(len(tt)), det_rate=float(d.mean()) if len(d) else np.nan,
               rmst60=rmst(tt["ttd"].to_numpy(float), d, 3600) / 60 if len(d) else np.nan,
               recall=float(((s >= thr) & y).sum() / max(1, y.sum())), n_pos=int(y.sum()))
    if 0 < y.sum() < len(y):
        from sklearn.metrics import average_precision_score
        out["pr_auc"] = float(average_precision_score(y, s))
    return out, ev, kinds


def main():
    pat = sys.argv[1] if len(sys.argv) > 1 else "cic2017_*_main"
    od = ROOT / "results/as3"
    od.mkdir(parents=True, exist_ok=True)
    eo = episodes_orig()
    eo.drop(columns=["hosts", "contacts"]).to_parquet(od / "episodes_orig.parquet", index=False)
    ec = episodes_with_hosts("cic2017", DAYS)
    print(f"epizod: düzeltilmiş {len(ec)} ({ec.groupby('group').size().to_dict()}); orijinal {len(eo)} ({eo.groupby('group').size().to_dict()})", flush=True)
    infil_hosts = set().union(*ec.loc[ec["group"] == "Infiltration", "hosts"]) if (ec["group"] == "Infiltration").any() else set()
    runs = [pathlib.Path(p) for p in sorted(glob.glob(str(ROOT / "results/runs" / pat)))]
    runs = [r for r in runs if (r / "scores_test.parquet").exists() and (r / "recal.json").exists()]
    rows = []
    for k, rd in enumerate(runs, 1):
        t0 = time.time()
        cfg = json.loads((rd / "config.json").read_text())
        thr = json.loads((rd / "recal.json").read_text())["thresholds"]
        refr = float(cfg.get("refractory", 300.0))
        sc = pd.read_parquet(rd / "scores_test.parquet")
        sc = sc[np.isfinite(sc["score"])].reset_index(drop=True)
        hours = test_hours(sc)
        so = sc.copy()
        so["cls"] = orig_instance_cls(sc, cfg)
        for b, t in thr.items():
            mc, evc, kc = metrics(sc, ec, float(t), hours, refr)
            mo, evo, ko = metrics(so, eo, float(t), hours, refr)
            # aynı alarm olayları (aynı skor + eşik): orijinalde yanlış, düzeltilmişte doğru olanlar
            j = pd.DataFrame({"host": evc["host"].to_numpy(), "t": evc["t"].to_numpy(), "kc": kc})
            j2 = pd.DataFrame({"host": evo["host"].to_numpy(), "t": evo["t"].to_numpy(), "ko": ko})
            jj = j.merge(j2, on=["host", "t"], how="inner")
            flip = jj[(jj["ko"] == "false") & (jj["kc"] == "true")]
            for lab, m in (("duzeltilmis", mc), ("orijinal", mo)):
                rows.append(dict(run_id=rd.name, sensor=cfg["sensor"], context=cfg["context"], det=cfg["det"], seed=cfg["seed"],
                                 budget=float(b), labels=lab, **m,
                                 flip_false_to_true=int(len(flip)), flip_infil=int(flip["host"].isin(infil_hosts).sum())))
        print(f"OK [{k}/{len(runs)}] {rd.name} ({time.time() - t0:.0f} sn)", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(od / "as3_runs.csv", index=False)
    d["cfg"] = d["sensor"].str[:2] + "|" + d["context"].str[:4] + "|" + d["det"]
    x = d[d["budget"] == 5.0].groupby(["cfg", "labels"])[["fa_per_hour", "det_rate", "rmst60", "recall", "pr_auc"]].mean().unstack("labels")
    x.columns = [f"{a}_{b[:4]}" for a, b in x.columns]
    fl = d[(d["budget"] == 5.0) & (d["labels"] == "orijinal")].groupby("cfg")[["flip_false_to_true", "flip_infil"]].mean()
    pd.set_option("display.width", 230)
    print("\n== AS3 (2017, B=5; tohum ortalaması): düzeltilmiş (duze) vs orijinal (orij) etiket ==")
    print(x.join(fl).round(3).to_string())
    print(f"\nflip_* = orijinal etikette 'yanlış', düzeltilmiş etikette 'doğru' sayılan alarm olayı (_infil: Infiltration host'larında)")
    print(f"Dosyalar: {od}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
