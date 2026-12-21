#!/usr/bin/env python3
"""F4 adım 3: beacon (periyodiklik) öznitelikleri (K24).

Çift: (iç host = başlatan, hedef IP, hedef port, protokol). Olay = akış başlangıcı (m_t_start); bir olay ancak
dışa verildiği dakikadan itibaren bilinir (m_t_export; nedensel, K35).
Her olay j anında, çiftin son 3600 sn'deki olaylarından (en fazla son 64) bağlantılar arası süreler (IAT):
  med = medyan(IAT), mad = medyan(|IAT - med|), score = 1 - min(1, mad/med), cv = std/ortalama
  Geçerlilik: olay sayısı >= 5 ve med >= 10 sn (saniye altı "sohbet" trafiği beacon sayılmaz).
Değer, olayın dışa verildiği dakikadan bir sonraki olaya kadar (en fazla 60 dk) geçerlidir.
Host-dakika başına öznitelikler (b_ öneki; pencere uzunluğundan bağımsız, model aşamasında pencere satırlarına eklenir):
  b_best_score, b_best_med_iat, b_best_cv, b_best_n   (en periyodik çift; skor < 0.5 ise tutulmaz)
  b_n_periodic                                         (skor >= 0.8 olan etkin çift sayısı)
Hiç aday yoksa b_best_score = 0, diğerleri NaN (model aşamasında eksik değer göstergesiyle).
NOT (7 Kasım teşhisi): bu "naif" IAT skoru kurumsal ağda neredeyse her host'ta ~1,0 (NTP, AD, telemetri) ve
Ares C2'si IAT 0,5-2 sn yoklama yaptığı için 10 sn alt sınırına takılıyor -> ayırt edici değil; ablasyon için tutulur.

Kalıcılık/nadirlik öznitelikleri (b_ext_*; K24r) — sadece DIŞ (genel IPv4 ve iç önek dışı; K72b) hedefler, çift = (host, hedef IP, port):
  persist = son 60 dk'da çiftle temas olan dakika sayısı / 60   (10/60 altı 0 kabul edilir)
  rate    = son 60 dk'daki bağlantı sayısı / 60  ·  cv = dakikalık sayıların değişim katsayısı (60 kova, sıfırlar dahil)
  pop     = hedef IP'ye o ana kadar bağlanmış farklı iç host sayısı / o ana kadar görülen iç host sayısı (nedensel)
  Host-dakika: en kalıcı çiftin persist/rate/cv/pop'u + b_ext_n_persist (persist >= 0.5) + b_ext_n_persist_rare
  (persist >= 0.5 ve pop <= 0.1). Hedefin nadirliği RITA tarzı beacon analizindeki "popülerlik" ölçütüne karşılık gelir.
Kullanım: uv run python -I scripts/beacon_features.py <cic2017|cic2018> <zeek|nfstream> <gün>
Çıktı: /data/features/beacon/<veri seti>/<sensör>/<gün>.parquet (m_host, m_end, b_*)
"""
import argparse
import ipaddress
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
NETS = {"cic2017": ipaddress.ip_network("192.168.10.0/24"), "cic2018": ipaddress.ip_network("172.31.64.0/18"),
        "ctu13": ipaddress.ip_network("147.32.0.0/16")}
DSDIR = {"cic2017": "cic-ids2017", "cic2018": "cse-cic-ids2018", "ctu13": "ctu-13"}  # K69: CTU-13 dış doğrulama
HIST, MAXEV, MINN, MINMED, KEEP, PERIODIC, HOLD = 3600.0, 64, 5, 10.0, 0.5, 0.8, 60


def pair_stats(ts, tb):
    """ts: başlangıç zamanları (sıralı), tb: geçerlilik dakikaları. Her olay için (score, med, cv, n) ya da NaN."""
    n = len(ts)
    out = np.full((n, 4), np.nan)
    lo = 0
    for j in range(n):
        while ts[j] - ts[lo] > HIST:
            lo += 1
        s = max(lo, j - MAXEV + 1)
        w = ts[s:j + 1]
        if len(w) < MINN:
            continue
        d = np.diff(w)
        med = np.median(d)
        if med < MINMED:
            continue
        mad = np.median(np.abs(d - med))
        m = d.mean()
        out[j] = (1.0 - min(1.0, mad / med), med, d.std() / m if m > 0 else np.nan, len(w))
    return out


S_ = 10 ** 10  # anahtar = id * S_ + dakika (dakika indeksi ~2,5e7; çakışma olmasın)


def persistence(x, inside, net=None):
    """Dış hedeflere kalıcılık/nadirlik öznitelikleri; host-dakika tablosu döndürür.
    K72b: dış hedef = genel IPv4 VE incelenen ağın iç önekinde değil (CTU-13'te 147.32.0.0/16 genel adres alanıdır)."""
    import ipaddress as _ip
    pub = {}
    for ip in pd.unique(x["m_b"]):
        try:
            a = _ip.ip_address(ip)
            pub[ip] = a.version == 4 and a.is_global and (net is None or a not in net)
        except ValueError:
            pub[ip] = False
    y = x[x["m_b"].map(pub).values].copy()
    if y.empty:
        return pd.DataFrame(columns=["m_host", "m_end"])
    y["b"] = np.ceil(y["m_t_export"] / 60.0).astype("int64")
    c = y.groupby(["m_a", "m_b", "m_dport", "b"]).size().rename("cnt").reset_index()
    c["pid"] = c.groupby(["m_a", "m_b", "m_dport"]).ngroup()
    c = c.sort_values(["pid", "b"]).reset_index(drop=True)
    K = c["pid"].to_numpy() * S_ + c["b"].to_numpy()
    cnt = c["cnt"].to_numpy().astype(float)
    cum = np.concatenate([[0.0], np.cumsum(cnt)])
    cum2 = np.concatenate([[0.0], np.cumsum(cnt ** 2)])
    lo = np.searchsorted(K, K - 59, "left")
    act = np.arange(len(K)) - lo + 1
    cand = pd.Series(act).groupby(c["pid"]).max()
    cand = set(cand[cand >= 10].index)
    c["cand"] = c["pid"].isin(cand)
    cc = c[c["cand"]]
    if cc.empty:
        return pd.DataFrame(columns=["m_host", "m_end"])
    nxt = cc.groupby("pid")["b"].shift(-1).fillna(cc["b"] + 60).to_numpy().astype("int64")
    bb = cc["b"].to_numpy()
    end = np.minimum(nxt, bb + 60)
    L = end - bb
    rep_idx = np.repeat(np.arange(len(cc)), L)
    e = bb[rep_idx] + np.concatenate([np.arange(k) for k in L])
    pid = cc["pid"].to_numpy()[rep_idx]
    q = pid * S_ + e
    hi = np.searchsorted(K, q, "right")
    lo2 = np.searchsorted(K, q - 59, "left")
    active = hi - lo2
    tot = cum[hi] - cum[lo2]
    tot2 = cum2[hi] - cum2[lo2]
    mean = tot / 60.0
    cv = np.sqrt(np.clip(tot2 / 60.0 - mean ** 2, 0, None)) / np.where(mean > 0, mean, np.nan)
    E = pd.DataFrame({"m_host": cc["m_a"].to_numpy()[rep_idx], "dst": cc["m_b"].to_numpy()[rep_idx], "e": e,
                      "persist": active / 60.0, "rate": mean, "cv": cv})
    E = E[E["persist"] >= 10 / 60.0]
    # nedensel popülerlik
    first = y.groupby(["m_b", "m_a"])["b"].min().reset_index()
    first["did"] = first.groupby("m_b").ngroup()
    first = first.sort_values(["did", "b"])
    Kd = first["did"].to_numpy() * S_ + first["b"].to_numpy()
    did_of = first.drop_duplicates("m_b").set_index("m_b")["did"]
    d = did_of.reindex(E["dst"]).to_numpy()
    npop = np.searchsorted(Kd, d * S_ + E["e"].to_numpy(), "right") - np.searchsorted(Kd, d * S_, "left")
    hfirst = np.sort(x.groupby("m_a")["m_t_export"].min().pipe(lambda s: np.ceil(s / 60.0)).to_numpy())
    nh = np.searchsorted(hfirst, E["e"].to_numpy(), "right")
    E["pop"] = npop / np.maximum(nh, 1)
    E["per"] = (E["persist"] >= 0.5).astype(int)
    E["rare"] = ((E["persist"] >= 0.5) & (E["pop"] <= 0.1)).astype(int)
    E = E.sort_values(["m_host", "e", "persist", "rate"], ascending=[True, True, False, False])
    best = E.drop_duplicates(["m_host", "e"])[["m_host", "e", "persist", "rate", "cv", "pop"]]
    agg = E.groupby(["m_host", "e"])[["per", "rare"]].sum().reset_index()
    out = best.merge(agg, on=["m_host", "e"]).rename(columns={
        "persist": "b_ext_persist", "rate": "b_ext_rate", "cv": "b_ext_cv", "pop": "b_ext_pop",
        "per": "b_ext_n_persist", "rare": "b_ext_n_persist_rare"})
    out.insert(1, "m_end", out.pop("e").astype("int64") * 60)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds", choices=["cic2017", "cic2018", "ctu13"])
    ap.add_argument("sensor", choices=["zeek", "nfstream"])
    ap.add_argument("day")
    a = ap.parse_args()
    d = DSDIR[a.ds]
    p = ROOT / f"features/flow/{d}/{a.sensor}/{a.day}.parquet"
    x = pq.read_table(p, columns=["m_kind", "m_keep", "m_cls", "m_a", "m_b", "m_dport", "m_t_start", "m_t_export", "c_proto"]).to_pandas()
    x = x[(x["m_kind"] == "final") & x["m_keep"] & (x["m_cls"] != "excluded_file")]
    net = NETS[a.ds]
    ips = pd.unique(x["m_a"])
    inside = {}
    for ip in ips:
        try:
            ad = ipaddress.ip_address(ip)
            inside[ip] = ad.version == 4 and ad in net
        except ValueError:
            inside[ip] = False
    x = x[x["m_a"].map(inside).values]
    ext = persistence(x, inside, net)
    key = ["m_a", "m_b", "m_dport", "c_proto"]
    cnt = x.groupby(key)["m_t_start"].transform("size")
    x = x[cnt >= MINN].sort_values(key + ["m_t_start"])
    x["tb"] = np.ceil(x["m_t_export"] / 60.0).astype("int64")
    segs = []
    for (h, *_), g in x.groupby(key, sort=False):
        ts, tb = g["m_t_start"].to_numpy(), g["tb"].to_numpy()
        if np.median(np.diff(ts)) < MINMED / 2:   # hızlı ön eleme: çiftin genel IAT'si çok küçük
            continue
        st = pair_stats(ts, tb)
        ok = st[:, 0] >= KEEP
        if not ok.any():
            continue
        start = tb
        nxt = np.append(tb[1:], tb[-1] + HOLD)
        end = np.minimum(nxt, tb + HOLD)          # [start, end) dakika
        idx = np.where(ok & (end > start))[0]
        if len(idx):
            segs.append(pd.DataFrame({"host": h, "s": start[idx], "e": end[idx], "score": st[idx, 0], "med": st[idx, 1],
                                      "cv": st[idx, 2], "n": st[idx, 3]}))
    od = ROOT / f"features/beacon/{d}/{a.sensor}"
    od.mkdir(parents=True, exist_ok=True)
    if segs:
        S = pd.concat(segs, ignore_index=True)
        L = (S["e"] - S["s"]).to_numpy()
        E = S.loc[S.index.repeat(L)].copy()
        E["b"] = E["s"].to_numpy() + np.concatenate([np.arange(k) for k in L])
        E["per"] = (E["score"] >= PERIODIC).astype(int)
        E = E.sort_values(["host", "b", "score"], ascending=[True, True, False])
        best = E.drop_duplicates(["host", "b"])[["host", "b", "score", "med", "cv", "n"]]
        nper = E.groupby(["host", "b"])["per"].sum().rename("b_n_periodic").reset_index()
        out = best.merge(nper, on=["host", "b"]).rename(columns={"host": "m_host", "score": "b_best_score",
                                                                  "med": "b_best_med_iat", "cv": "b_best_cv", "n": "b_best_n"})
        out.insert(1, "m_end", out.pop("b").astype("int64") * 60)
    else:
        out = pd.DataFrame(columns=["m_host", "m_end", "b_best_score", "b_best_med_iat", "b_best_cv", "b_best_n", "b_n_periodic"])
    out = out.merge(ext, on=["m_host", "m_end"], how="outer")
    for c in ["b_ext_persist", "b_ext_n_persist", "b_ext_n_persist_rare"]:
        out[c] = out[c].fillna(0.0)
    out["b_best_score"] = out["b_best_score"].fillna(0.0)
    out["b_n_periodic"] = out["b_n_periodic"].fillna(0.0)
    out.to_parquet(od / f"{a.day}.parquet", index=False)
    rep = dict(ds=a.ds, sensor=a.sensor, day=a.day, candidate_pairs=int(x.groupby(key).ngroups) if len(x) else 0,
               host_minutes=int(len(out)), hosts=int(out["m_host"].nunique()) if len(out) else 0,
               periodic_host_minutes=int((out["b_n_periodic"] > 0).sum()) if len(out) else 0,
               top_hosts=out.groupby("m_host")["b_best_score"].mean().sort_values(ascending=False).head(10).round(3).to_dict()
               if len(out) else {},
               top_rare_persist=out.groupby("m_host")["b_ext_n_persist_rare"].mean().sort_values(ascending=False).head(12).round(3).to_dict()
               if len(out) else {},
               top_persist_rate=out[out["b_ext_persist"] >= 0.5].groupby("m_host")["b_ext_rate"].median().sort_values(ascending=False).head(12).round(2).to_dict()
               if len(out) else {})
    (od / f"{a.day}.report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps(rep, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
