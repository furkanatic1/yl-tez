#!/usr/bin/env python3
"""F4 adım 1: akış düzeyi öznitelik tabloları (Zeek / NFStream).

Sütun önekleri (model aşamasında kullanım):
  m_*  meta  — ASLA öznitelik olarak verilmez (kimlik, zaman, etiket, IP'ler, kaynak dosya)
  f_*  sayısal öznitelik (ham; log1p/ölçekleme/eksik değer işleme model aşamasında, eğitim verisine uyarlanarak)
  c_*  kategorik öznitelik (ham dizgi; kodlama model aşamasında, sözlük eğitim verisinden)
Meta: m_sid, m_kind (final | snapshot), m_t_start, m_t_last, m_t_export (alarmın üretilebildiği an, K21),
      m_a, m_b (başlatan/karşı IP), m_dport, m_cls, m_family, m_inferred, m_keep (K29 tekilleştirme), m_src_file
K21 dışa verme anı (varsayılanlar; teyit edilecek, parametrik):
  Zeek  : TCP kapanmış/RST/REJ/S0 -> son paket + 5 sn; TCP S1/OTH (kapanmamış) -> + tcp_inactivity 300 sn;
          UDP/ICMP -> + 60 sn. conn_long ara kayıtları ayrı satır (m_kind = snapshot), anı = ts + duration.
  NFStream: expiration_id == 1 (active timeout) -> max(son paket, ilk paket + active); diğer -> son paket + idle.
Kullanım: uv run python -I scripts/flow_features.py <cic2017|cic2018> <zeek|nfstream> <gün> [--export-delay on|off]
Çıktı: /data/features/flow/<veri seti>/<sensör>/<gün>.parquet
"""
import argparse
import json
import math
import os
import pathlib
import sys
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
ZEEK_CLOSED = {"SF", "RSTO", "RSTR", "RSTOS0", "RSTRH", "REJ", "SH", "SHR", "S2", "S3", "S0"}
HIST = "SHADFRCTIQW"
NF_IDLE, NF_ACTIVE = 120.0, 300.0
NF_DROP = {"id", "expiration_id", "src_ip", "src_mac", "src_oui", "src_port", "dst_ip", "dst_mac", "dst_oui", "dst_port",
           "vlan_id", "tunnel_id", "ip_version", "protocol", "src_file", "fix_status",
           "bidirectional_first_seen_ms", "bidirectional_last_seen_ms", "src2dst_first_seen_ms", "src2dst_last_seen_ms",
           "dst2src_first_seen_ms", "dst2src_last_seen_ms", "application_name", "application_category_name",
           "requested_server_name", "client_fingerprint", "server_fingerprint", "user_agent", "content_type"}


def entropy(s):
    if not isinstance(s, str) or not s:
        return np.nan
    c = Counter(s)
    n = len(s)
    return -sum(v / n * math.log2(v / n) for v in c.values())


def slen(s):
    """Dizgi uzunluğu; boş/eksik -> NaN (sütun tamamen boşsa da çalışır)."""
    n = pd.Series(s).fillna("").astype(str).str.len().astype(float)
    return n.where(n > 0)


DSDIR = {"cic2017": "cic-ids2017", "cic2018": "cse-cic-ids2018", "ctu13": "ctu-13"}  # K69: CTU-13 dış doğrulama


def paths(ds):
    return DSDIR[ds]


def labels(ds, sensor, day, n):
    d = paths(ds)
    f = pd.read_parquet(ROOT / f"labels/final/{d}/{sensor}/{day}.parquet").sort_values("sid").reset_index(drop=True)
    assert len(f) == n, "etiket satır sayısı uyuşmuyor"
    keep = np.ones(n, dtype=bool)
    dd = ROOT / f"labels/final/{d}/{sensor}/{day}.dedup.parquet"
    if dd.exists():
        keep = pd.read_parquet(dd).sort_values("sid")["keep"].to_numpy()
    return f, keep


def zeek_aggs(zdir, uids):
    """Protokol loglarından uid başına toplamlar (ts ile; snapshot satırları için zaman filtresi uygulanır)."""
    out = {}
    def rd(name, cols):
        p = zdir / f"{name}.parquet"
        if not p.exists():
            return None
        t = pq.read_table(p, columns=[c for c in cols if c in pq.read_schema(p).names]).to_pandas()
        return t[t["uid"].isin(uids)]
    dns = rd("dns", ["uid", "ts", "query", "qtype", "rcode", "rejected"])
    if dns is not None and len(dns):
        q = dns["query"].astype(object)
        ent = {s: entropy(s) for s in q.dropna().unique()}
        out["dns"] = pd.DataFrame({"uid": dns["uid"], "ts": dns["ts"], "f_dns_qlen": slen(q).values, "f_dns_qent": q.map(ent),
                                   "f_dns_nx": (dns["rcode"] == 3).astype(float),
                                   "f_dns_q_a": (dns["qtype"] == 1).astype(float), "f_dns_q_aaaa": (dns["qtype"] == 28).astype(float),
                                   "f_dns_q_txt": (dns["qtype"] == 16).astype(float), "f_dns_q_ptr": (dns["qtype"] == 12).astype(float),
                                   "f_dns_rejected": dns["rejected"].astype(float) if "rejected" in dns else np.nan})
    http = rd("http", ["uid", "ts", "method", "status_code", "uri", "user_agent", "request_body_len", "response_body_len"])
    if http is not None and len(http):
        sc = http["status_code"].astype(float)
        out["http"] = pd.DataFrame({"uid": http["uid"], "ts": http["ts"],
                                    "f_http_post": (http["method"] == "POST").astype(float),
                                    "f_http_4xx": ((sc >= 400) & (sc < 500)).astype(float), "f_http_5xx": (sc >= 500).astype(float),
                                    "f_http_urilen": slen(http["uri"]).values,
                                    "f_http_ualen": slen(http["user_agent"]).values,
                                    "f_http_reqbody": http["request_body_len"].astype(float),
                                    "f_http_respbody": http["response_body_len"].astype(float)})
    ssl = rd("ssl", ["uid", "ts", "version", "server_name", "established", "resumed"])
    if ssl is not None and len(ssl):
        out["ssl"] = pd.DataFrame({"uid": ssl["uid"], "ts": ssl["ts"],
                                   "f_ssl_nosni": ssl["server_name"].isna().astype(float),
                                   "f_ssl_est": ssl["established"].astype(float), "f_ssl_resumed": ssl["resumed"].astype(float),
                                   "c_ssl_version": ssl["version"].astype(object)})
    ssh = rd("ssh", ["uid", "ts", "auth_attempts", "auth_success"])
    if ssh is not None and len(ssh):
        out["ssh"] = pd.DataFrame({"uid": ssh["uid"], "ts": ssh["ts"], "f_ssh_auth_attempts": ssh["auth_attempts"].astype(float),
                                   "f_ssh_auth_success": ssh["auth_success"].astype(float)})
    weird = rd("weird", ["uid", "ts"])
    if weird is not None and len(weird):
        out["weird"] = pd.DataFrame({"uid": weird["uid"], "ts": weird["ts"], "f_weird": 1.0})
    return out


def agg_by_uid(aggs, keys):
    """keys: DataFrame(uid, t_cut). Her log için t_cut'tan önceki kayıtların uid başına özeti."""
    res = keys[["uid"]].copy()
    for name, a in aggs.items():
        m = keys[["uid", "t_cut"]].reset_index().merge(a, on="uid")
        m = m[m["ts"] <= m["t_cut"] + 1e-6]
        num = [c for c in a.columns if c.startswith("f_")]
        g = m.groupby("index")
        s = g[num].mean() if name not in ("weird",) else g[num].sum()
        s[f"f_{name}_n"] = g.size()
        if name == "ssl":
            s["c_ssl_version"] = g["c_ssl_version"].first()
        res = res.join(s, how="left")
    return res.drop(columns=["uid"])


def zeek(ds, day, export_delay):
    d = paths(ds)
    zdir = ROOT / f"interim/zeek/{d}/{day}/parquet"
    cols = ["ts", "uid", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p", "proto", "service", "duration", "orig_bytes",
            "resp_bytes", "conn_state", "missed_bytes", "history", "orig_pkts", "orig_ip_bytes", "resp_pkts", "resp_ip_bytes"]
    sch = pq.read_schema(zdir / "conn.parquet").names
    conn = pq.read_table(zdir / "conn.parquet", columns=cols + (["src_file"] if "src_file" in sch else [])).to_pandas()
    lab, keep = labels(ds, "zeek", day, len(conn))
    conn["m_sid"] = np.arange(len(conn))
    conn["m_kind"] = "final"
    rows = [conn]
    lp = zdir / "conn_long.parquet"
    if lp.exists():
        lg = pq.read_table(lp, columns=[c for c in conn.columns if c in pq.read_schema(lp).names]).to_pandas()
        sid_of = pd.Series(conn["m_sid"].values, index=conn["uid"].values)
        sid_of = sid_of[~sid_of.index.duplicated()]
        lg = lg[lg["uid"].isin(sid_of.index)].copy()
        lg["m_sid"] = sid_of.loc[lg["uid"]].values
        lg["m_kind"] = "snapshot"
        rows.append(lg)
    x = pd.concat(rows, ignore_index=True)
    dur = x["duration"].fillna(0.0)
    x["m_t_last"] = x["ts"] + dur
    st = x["conn_state"].astype(object)
    if export_delay:
        delay = np.where(x["proto"] == "tcp", np.where(st.isin(ZEEK_CLOSED), 5.0, 300.0), 60.0)
        delay = np.where(x["m_kind"] == "snapshot", 0.0, delay)
    else:
        delay = 0.0
    out = pd.DataFrame({"m_sid": x["m_sid"], "m_kind": x["m_kind"], "m_t_start": x["ts"], "m_t_last": x["m_t_last"],
                        "m_t_export": x["m_t_last"] + delay, "m_a": x["id.orig_h"], "m_b": x["id.resp_h"],
                        "m_dport": x["id.resp_p"]})
    ob, rb = x["orig_bytes"].astype(float), x["resp_bytes"].astype(float)
    op, rp = x["orig_pkts"].astype(float), x["resp_pkts"].astype(float)
    oib, rib = x["orig_ip_bytes"].astype(float), x["resp_ip_bytes"].astype(float)
    f = {"f_duration": dur, "f_orig_bytes": ob, "f_resp_bytes": rb, "f_orig_pkts": op, "f_resp_pkts": rp,
         "f_orig_ip_bytes": oib, "f_resp_ip_bytes": rib, "f_missed_bytes": x["missed_bytes"].astype(float),
         "f_bytes_ratio": ob / (ob + rb).replace(0, np.nan), "f_pkts_ratio": op / (op + rp).replace(0, np.nan),
         "f_orig_pkt_size": oib / op.replace(0, np.nan), "f_resp_pkt_size": rib / rp.replace(0, np.nan),
         "f_noreply": st.isin(["S0", "REJ", "RSTOS0", "SH", "OTH"]).astype(float)}
    h = x["history"].fillna("").astype(str)
    for ch in HIST:
        f[f"f_h_o{ch}"] = h.str.contains(ch, regex=False).astype(float)
        f[f"f_h_r{ch.lower()}"] = h.str.contains(ch.lower(), regex=False).astype(float)
    out = out.assign(**f, c_proto=x["proto"].astype(object), c_conn_state=st, c_service=x["service"].astype(object))
    aggs = zeek_aggs(zdir, set(x["uid"]))
    out = pd.concat([out, agg_by_uid(aggs, pd.DataFrame({"uid": x["uid"].values, "t_cut": out["m_t_last"].values}))], axis=1)
    if "src_file" in x:
        out["m_src_file"] = x["src_file"].values
    return out, lab, keep


def nfstream(ds, day, export_delay):
    d = paths(ds)
    p = ROOT / (f"interim/nfstream/{d}/{day}.parquet")
    x = pq.read_table(p).to_pandas()
    lab, keep = labels(ds, "nfstream", day, len(x))
    first, last = x["bidirectional_first_seen_ms"] / 1e3, x["bidirectional_last_seen_ms"] / 1e3
    if export_delay:
        texp = np.where(x["expiration_id"] == 1, np.maximum(last, first + NF_ACTIVE), last + NF_IDLE)
    else:
        texp = last
    out = pd.DataFrame({"m_sid": np.arange(len(x)), "m_kind": "final", "m_t_start": first, "m_t_last": last, "m_t_export": texp,
                        "m_a": x["src_ip"], "m_b": x["dst_ip"], "m_dport": x["dst_port"]})
    num = [c for c in x.columns if c not in NF_DROP and pd.api.types.is_numeric_dtype(x[c])]
    f = {f"f_{c}": x[c].astype(float) for c in num}
    sni_len = slen(x["requested_server_name"])
    f.update(f_sni_missing=sni_len.isna().astype(float), f_sni_len=sni_len,
             f_ua_len=slen(x["user_agent"]),
             f_noreply=(x["dst2src_packets"] == 0).astype(float))
    out = out.assign(**f, c_proto=x["protocol"].astype(str), c_app_cat=x["application_category_name"].astype(object),
                     c_app=x["application_name"].astype(object))
    if "src_file" in x:
        out["m_src_file"] = x["src_file"].values
    return out, lab, keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds", choices=["cic2017", "cic2018", "ctu13"])
    ap.add_argument("sensor", choices=["zeek", "nfstream"])
    ap.add_argument("day")
    ap.add_argument("--export-delay", choices=["on", "off"], default="on")
    a = ap.parse_args()
    fn = zeek if a.sensor == "zeek" else nfstream
    out, lab, keep = fn(a.ds, a.day, a.export_delay == "on")
    sid = out["m_sid"].to_numpy()
    out["m_cls"] = lab["cls"].to_numpy()[sid]
    out["m_family"] = lab["family"].to_numpy()[sid]
    out["m_inferred"] = lab["inferred"].to_numpy()[sid]
    out["m_keep"] = keep[sid]
    od = ROOT / f"features/flow/{paths(a.ds)}/{a.sensor}"
    od.mkdir(parents=True, exist_ok=True)
    tag = "" if a.export_delay == "on" else ".nodelay"
    out.to_parquet(od / f"{a.day}{tag}.parquet", index=False)
    rep = dict(ds=a.ds, sensor=a.sensor, day=a.day, rows=int(len(out)), snapshots=int((out["m_kind"] == "snapshot").sum()),
               f_cols=sum(c.startswith("f_") for c in out.columns), c_cols=sum(c.startswith("c_") for c in out.columns),
               export_minus_last_p50=float(np.nanmedian(out["m_t_export"] - out["m_t_last"])),
               classes={k: int(v) for k, v in out.loc[out["m_kind"] == "final", "m_cls"].value_counts().items()})
    (od / f"{a.day}{tag}.report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps(rep, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
