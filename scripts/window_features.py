#!/usr/bin/env python3
"""F4 adım 2: host pencere öznitelikleri (K34, K37, K38).

Pencere: her iç host için her dakika sonunda e (adım 60 sn) biten, W sn uzunluğunda pencere (e-W, e].
Bir akış pencereye DIŞA VERİLME anına göre girer (m_t_export, K35): kova = ceil(t_export/60) -> nedensel.
Girdi akışları: m_kind == final, m_keep (K29), m_cls != excluded_file (K33 R0); sadece IPv4 iç host'lar (K38).
Bir akış başlatanın penceresine "out", karşı tarafın penceresine "in" olarak girer (iç-iç akış ikisine de).
Host'un ilk ve son görüldüğü dakika arasındaki boş dakikalar sıfırla doldurulur (K37).

Öznitelikler (w_ öneki; sensörden bağımsız çekirdek + sensöre özgü):
  çekirdek : out_n, in_n, out_fwd_bytes, out_bwd_bytes, in_fwd_bytes, in_bwd_bytes, out_byte_asym, out_noreply_ratio,
             in_noreply_ratio, out_dur_mean, out_dur_std, out_distinct_dst, out_distinct_dport, in_distinct_src,
             out_new_dst (son 3600 sn'de görülmemiş hedefler) ve oranı, out_svc_entropy
  Zeek     : dns_q, dns_nx_ratio, dns_qent_mean, tls_n, tls_nosni_ratio
  NFStream : dns_flows (hedef port 53), tls_n, tls_nosni_ratio (uygulama adı TLS içeriyor)
Meta (m_): m_host, m_end (pencere sonu, epoch sn), m_W, m_flows, m_attack_n, m_attack_noninf_n, m_ignore_n,
           m_warmup (host'un o günkü ilk 60 dk'sı; yeni-hedef özniteliği güvenilmez)
Etiket (K34): m_attack_n > 0 -> saldırı penceresi; m_ignore_n = attempted/background/unmatched/uncertain akış sayısı.

Kullanım: uv run python -I scripts/window_features.py <cic2017|cic2018> <zeek|nfstream> <gün> [--W 60,300,900]
Çıktı: /data/features/window/<veri seti>/<sensör>/<gün>_W<W>.parquet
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
IGNORE = {"attempted", "background", "unmatched", "uncertain"}
NEW_HORIZON_MIN = 60


def internal_map(ips, net):
    out = {}
    for ip in ips:
        try:
            a = ipaddress.ip_address(ip)
            out[ip] = a.version == 4 and a in net
        except ValueError:
            out[ip] = False
    return out


def load(ds, sensor, day):
    d = DSDIR[ds]
    p = ROOT / f"features/flow/{d}/{sensor}/{day}.parquet"
    names = pq.read_schema(p).names
    base = ["m_kind", "m_t_export", "m_a", "m_b", "m_dport", "m_cls", "m_inferred", "m_keep", "f_noreply"]
    if sensor == "zeek":
        cols = base + ["f_orig_bytes", "f_resp_bytes", "f_duration", "c_service", "f_dns_n", "f_dns_nx", "f_dns_qent",
                       "f_ssl_n", "f_ssl_nosni"]
    else:
        cols = base + ["f_src2dst_bytes", "f_dst2src_bytes", "f_bidirectional_duration_ms", "c_app_cat", "c_app", "f_sni_missing"]
    x = pq.read_table(p, columns=[c for c in cols if c in names]).to_pandas()
    x = x[(x["m_kind"] == "final") & x["m_keep"] & (x["m_cls"] != "excluded_file")].copy()
    if sensor == "zeek":
        x["fwd"], x["bwd"] = x["f_orig_bytes"].fillna(0), x["f_resp_bytes"].fillna(0)
        x["dur"] = x["f_duration"].fillna(0)
        x["svc"] = x["c_service"].fillna("none").astype(str).str.split(",").str[0]
        n = x["f_dns_n"].fillna(0)
        x["dns_q"], x["dns_nx"], x["dns_qent"] = n, (x["f_dns_nx"].fillna(0) * n), (x["f_dns_qent"].fillna(0) * n)
        x["tls"] = x["f_ssl_n"].fillna(0).clip(upper=1)
        x["tls_nosni"] = x["tls"] * x["f_ssl_nosni"].fillna(0)
    else:
        x["fwd"], x["bwd"] = x["f_src2dst_bytes"].fillna(0), x["f_dst2src_bytes"].fillna(0)
        x["dur"] = x["f_bidirectional_duration_ms"].fillna(0) / 1e3
        x["svc"] = x["c_app_cat"].fillna("none").astype(str)
        x["dns_q"] = (x["m_dport"] == 53).astype(float)
        x["dns_nx"] = 0.0
        x["dns_qent"] = 0.0
        x["tls"] = x["c_app"].fillna("").astype(str).str.contains("TLS").astype(float)
        x["tls_nosni"] = x["tls"] * x["f_sni_missing"].fillna(0)
    x["b"] = np.ceil(x["m_t_export"] / 60.0).astype("int64")
    x["att"] = (x["m_cls"] == "attack").astype(int)
    x["att_ni"] = ((x["m_cls"] == "attack") & ~x["m_inferred"].fillna(False).astype(bool)).astype(int)
    x["ign"] = x["m_cls"].isin(IGNORE).astype(int)
    x["nr"] = x["f_noreply"].fillna(0)
    x["dur2"] = x["dur"] ** 2
    return x


def per_minute(x, net):
    imap = internal_map(pd.unique(pd.concat([x["m_a"], x["m_b"]])), net)
    ia, ib = x["m_a"].map(imap).values, x["m_b"].map(imap).values
    out = x[ia].assign(host=lambda d: d["m_a"], other=lambda d: d["m_b"])
    inn = x[ib].assign(host=lambda d: d["m_b"], other=lambda d: d["m_a"])
    ga = out.groupby(["host", "b"])
    A = pd.DataFrame({"out_n": ga.size(), "out_fwd": ga["fwd"].sum(), "out_bwd": ga["bwd"].sum(), "out_nr": ga["nr"].sum(),
                      "out_dur": ga["dur"].sum(), "out_dur2": ga["dur2"].sum(),
                      "dns_q": ga["dns_q"].sum(), "dns_nx": ga["dns_nx"].sum(), "dns_qent": ga["dns_qent"].sum(),
                      "tls": ga["tls"].sum(), "tls_nosni": ga["tls_nosni"].sum()})
    gb = inn.groupby(["host", "b"])
    B = pd.DataFrame({"in_n": gb.size(), "in_fwd": gb["fwd"].sum(), "in_bwd": gb["bwd"].sum(), "in_nr": gb["nr"].sum()})
    both = pd.concat([out[["host", "b", "att", "att_ni", "ign"]], inn[["host", "b", "att", "att_ni", "ign"]]])
    # iç-iç akış iki kez sayılmasın diye etiket sayımları akış başına: aynı satır out ve in'de varsa ikisinde de görünür;
    # pencere etiketi host bazında olduğu için bu doğru (her iki host'un penceresi o akışı içerir).
    gl = both.groupby(["host", "b"])
    L = pd.DataFrame({"flows": gl.size(), "att": gl["att"].sum(), "att_ni": gl["att_ni"].sum(), "ign": gl["ign"].sum()})
    svc = out.groupby(["host", "b", "svc"]).size().unstack(fill_value=0)
    svc.columns = [f"svc_{c}" for c in svc.columns]
    M = L.join(A, how="outer").join(B, how="outer").join(svc, how="outer").fillna(0.0)
    return M, out, inn


def grid(M):
    r = M.reset_index().groupby("host")["b"].agg(["min", "max"])
    idx = [(h, b) for h, (lo, hi) in r.iterrows() for b in range(int(lo), int(hi) + 1)]
    return M.reindex(pd.MultiIndex.from_tuples(idx, names=["host", "b"]), fill_value=0.0)


def rolling_sum(G, k):
    """Host başına son k dakikanın toplamı (kümülatif fark)."""
    cs = G.groupby(level="host").cumsum()
    lag = cs.groupby(level="host").shift(k).fillna(0.0)
    return cs - lag


def distinct_rolling(df, key, k, gidx):
    """(host, key) çiftlerinin son k dakikadaki farklı sayısı; gidx: grid MultiIndex."""
    u = df[["host", key, "b"]].drop_duplicates().sort_values(["host", key, "b"])
    if u.empty:
        return pd.Series(0.0, index=gidx)
    s, e = u["b"].values, u["b"].values + k - 1
    grp = (u["host"].astype(str) + "\x00" + u[key].astype(str)).values
    prev_end = pd.Series(e).groupby(grp).cummax().groupby(grp).shift().values
    new = pd.isna(prev_end) | (s > np.nan_to_num(prev_end, nan=-1e18) + 1)
    iid = np.cumsum(new)
    m = pd.DataFrame({"host": u["host"].values, "s": s, "e": e, "iid": iid}).groupby("iid").agg(host=("host", "first"),
                                                                                               s=("s", "min"), e=("e", "max"))
    ev = pd.concat([pd.DataFrame({"host": m["host"], "b": m["s"], "d": 1}), pd.DataFrame({"host": m["host"], "b": m["e"] + 1, "d": -1})])
    ev = ev.groupby(["host", "b"])["d"].sum()
    ev = ev.reindex(gidx.union(ev.index), fill_value=0).groupby(level="host").cumsum()
    return ev.reindex(gidx).astype(float)


def new_dst_flags(out):
    u = out[["host", "other", "b"]].drop_duplicates().sort_values(["host", "other", "b"])
    prev = u.groupby(["host", "other"])["b"].shift()
    u["new"] = (prev.isna() | (u["b"] - prev > NEW_HORIZON_MIN)).astype(float)
    return u.groupby(["host", "b"])["new"].sum()


def entropy_rows(C):
    tot = C.sum(axis=1).replace(0, np.nan)
    p = C.div(tot, axis=0)
    return -(p * np.log2(p.where(p > 0))).sum(axis=1).where(tot.notna(), np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds", choices=["cic2017", "cic2018", "ctu13"])
    ap.add_argument("sensor", choices=["zeek", "nfstream"])
    ap.add_argument("day")
    ap.add_argument("--W", default="60,300,900")
    ap.add_argument("--min-out", type=int, default=0,
                    help="K69: yalnız gün içinde en az bu kadar akış BAŞLATAN iç host için pencere (0 = hepsi; ana protokol)")
    a = ap.parse_args()
    net = NETS[a.ds]
    x = load(a.ds, a.sensor, a.day)
    M, out, inn = per_minute(x, net)
    G = grid(M)
    n_all = int(G.index.get_level_values("host").nunique())
    if a.min_out > 0:  # K69 (CTU-13): varlık envanteri = akış başlatan iç IP; yalnız gelen taramayla görünen adresler dışarıda
        act = out.groupby("host").size()
        G = G[G.index.get_level_values("host").isin(act[act >= a.min_out].index)]
    gidx = G.index
    first_b = pd.Series(gidx.get_level_values("b"), index=gidx).groupby(level="host").transform("min")
    newm = new_dst_flags(out).reindex(gidx, fill_value=0.0)
    d = DSDIR[a.ds]
    od = ROOT / f"features/window/{d}/{a.sensor}"
    od.mkdir(parents=True, exist_ok=True)
    rep = dict(ds=a.ds, sensor=a.sensor, day=a.day, hosts=int(gidx.get_level_values("host").nunique()), rows=int(len(gidx)),
               flows_used=int(len(x)), W={}, min_out=a.min_out, hosts_dropped=n_all - int(gidx.get_level_values("host").nunique()))
    svc_cols = [c for c in G.columns if c.startswith("svc_")]
    for W in [int(w) for w in a.W.split(",")]:
        k = W // 60
        S = rolling_sum(G, k)
        Nw = rolling_sum(newm.to_frame("n"), k)["n"]
        on, inn_n = S["out_n"], S["in_n"]
        f = pd.DataFrame(index=gidx)
        f["w_out_n"], f["w_in_n"] = on, inn_n
        f["w_out_fwd_bytes"], f["w_out_bwd_bytes"] = S["out_fwd"], S["out_bwd"]
        f["w_in_fwd_bytes"], f["w_in_bwd_bytes"] = S["in_fwd"], S["in_bwd"]
        tb = (S["out_fwd"] + S["out_bwd"]).replace(0, np.nan)
        f["w_out_byte_asym"] = (S["out_fwd"] - S["out_bwd"]) / tb
        f["w_out_noreply_ratio"] = S["out_nr"] / on.replace(0, np.nan)
        f["w_in_noreply_ratio"] = S["in_nr"] / inn_n.replace(0, np.nan)
        mean = S["out_dur"] / on.replace(0, np.nan)
        f["w_out_dur_mean"] = mean
        f["w_out_dur_std"] = np.sqrt((S["out_dur2"] / on.replace(0, np.nan) - mean ** 2).clip(lower=0))
        f["w_out_distinct_dst"] = distinct_rolling(out, "other", k, gidx)
        f["w_out_distinct_dport"] = distinct_rolling(out, "m_dport", k, gidx)
        f["w_in_distinct_src"] = distinct_rolling(inn, "other", k, gidx)
        f["w_out_new_dst"] = Nw
        f["w_out_new_dst_ratio"] = Nw / f["w_out_distinct_dst"].replace(0, np.nan)
        f["w_out_svc_entropy"] = entropy_rows(S[svc_cols]) if svc_cols else np.nan
        f["w_dns_q"] = S["dns_q"]
        if a.sensor == "zeek":
            f["w_dns_nx_ratio"] = S["dns_nx"] / S["dns_q"].replace(0, np.nan)
            f["w_dns_qent_mean"] = S["dns_qent"] / S["dns_q"].replace(0, np.nan)
        f["w_tls_n"] = S["tls"]
        f["w_tls_nosni_ratio"] = S["tls_nosni"] / S["tls"].replace(0, np.nan)
        f = f.reset_index()
        f.insert(0, "m_host", f.pop("host"))
        f.insert(1, "m_end", f["b"].astype("int64") * 60)
        f.insert(2, "m_W", W)
        f["m_flows"], f["m_attack_n"], f["m_attack_noninf_n"], f["m_ignore_n"] = (
            S["flows"].values, S["att"].values, S["att_ni"].values, S["ign"].values)
        f["m_warmup"] = (gidx.get_level_values("b") - first_b.values) < NEW_HORIZON_MIN
        f = f.drop(columns=["b"])
        f.to_parquet(od / f"{a.day}_W{W}.parquet", index=False)
        rep["W"][str(W)] = dict(rows=int(len(f)), attack_windows=int((f["m_attack_n"] > 0).sum()),
                                attack_windows_noninf=int((f["m_attack_noninf_n"] > 0).sum()),
                                empty_windows=int((f["m_flows"] == 0).sum()))
    (od / f"{a.day}.report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps(rep, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
