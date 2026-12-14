#!/usr/bin/env python3
"""K69 CTU-13 dış doğrulama pilotu (KEŞİFSEL; analiz planı v1'de YOK): Zeek akış etiketleri, epizodlar, tutarlılık raporu.

Kaynak: Stratosphere CTU-13 (García vd., 2014). Senaryo 9 = CTU-Malware-Capture-Botnet-50 (Neris, 10 enfekte Windows XP VM).
Zaman çizelgesi senaryo README'sinden (yerel saat CEST = UTC+2): VM'ler ~12:27'de açıldı, 14:19'a kadar enfeksiyonsuz
("normal capture"), bot başına enfeksiyon anı aşağıda, 17:10:28'de VM'ler durduruldu.
ÖNEMLİ: binetflow'daki From-Botnet etiketi IP bazlıdır ve VM AÇILIŞINDAN itibaren konur (ilk From-Botnet akışları
12:28–12:42 CEST); bu yüzden epizod başlangıcı etiketten değil README enfeksiyon anından alınır.

Akış sınıfları (Zeek conn kaydı; sid = conn.parquet satır sırası, flow_features.py ile aynı):
  attack    : BAŞLATAN enfekte VM, karşı uç iç ağ dışı, t_start ∈ [enfeksiyon anı, VM durdurma]
  uncertain : enfeksiyondan sonra VM'nin taraf olduğu diğer akışlar (iç karşı uç: DNS çözücü, diğer VM'ler; ya da VM'nin
              YANITLAYAN olduğu dış akışlar = To-Botnet) -> yoksay sınıfı. IP bazlı etiket bunları altyapı/arka plan
              trafiğinden ayıramaz; paylaşılan bir sunucudaki alarm "tespit" sayılmasın diye saldırı yapılmaz.
  benign    : geri kalan her şey. family sütunu kaynağı ayırır: normal (doğrulanmış normal host) | bot_pre (enfeksiyon
              öncesi VM; README'ye göre temiz) | background (etiketsiz arka plan) | bot_post_stop
Epizod: bot başına tek epizod; start = enfeksiyon anı, end = o botun son saldırı akışının bitişi. Saldırı akışları arasındaki
  en büyük boşluk raporlanır (> 900 sn ise ana protokolde epizod bölünürdü; uyarı verilir).
Çıktılar:
  /data/labels/final/ctu-13/zeek/<gün>.parquet       (sid, cls, family, inferred)
  /data/labels/episodes/episodes_ctu13_d900.parquet  (day, group, subject, episode, start, end, n_flows, first_attack_s, max_gap_s)
  /data/labels/ctu13/<gün>_meta.json                 (botlar, enfeksiyon anları, t_cut, t_stop, normal host'lar)
  /data/labels/ctu13/<gün>_report.json               (tutarlılık raporu: bot davranışı enfeksiyon öncesi/sonrası, iç temaslar,
                                                      binetflow kıyası)
Kullanım: .venv/bin/python -I scripts/ctu13_prepare.py s09 [--binetflow /data/raw/ctu13/s09/capture20110817.binetflow]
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
SCEN = {
    "s09": dict(
        capture="CTU-Malware-Capture-Botnet-50 (Neris)", date="2011-08-17", utc_offset_h=2, net="147.32.0.0/16",
        infections={"147.32.84.165": "14:24:08", "147.32.84.191": "14:43:20", "147.32.84.192": "14:48:20",
                    "147.32.84.193": "14:54:45", "147.32.84.204": "14:56:07", "147.32.84.205": "14:57:58",
                    "147.32.84.206": "15:00:42", "147.32.84.207": "15:01:56", "147.32.84.208": "15:03:13",
                    "147.32.84.209": "15:04:54"},
        clean_until="14:19:00", vm_stop="17:10:28",
        normal=["147.32.84.170", "147.32.84.134", "147.32.84.164"],
        normal_weak=["147.32.87.36", "147.32.80.9", "147.32.87.11"]),
}


def to_utc(date, hms, off_h):
    """Yerel saat (UTC+off_h) -> UTC epoch sn (saat dilimi veritabanına bağımlı değil)."""
    return float(pd.Timestamp(f"{date} {hms}", tz="UTC").timestamp() - off_h * 3600)


def loc(t, off_h):
    return (pd.Timestamp(float(t), unit="s") + pd.Timedelta(hours=off_h)).strftime("%H:%M:%S") if np.isfinite(t) else None


def internal_map(ips, net):
    out = {}
    for ip in ips:
        try:
            a = ipaddress.ip_address(ip)
            out[ip] = a.version == 4 and a in net
        except ValueError:
            out[ip] = False
    return out


def binetflow_check(path, bots, normal, off_h, inf):
    """binetflow etiketleriyle kıyas: From-Botnet kaynakları = bot listesi mi; bot başına ilk From-Botnet anı (VM açılışı)
    ve enfeksiyondan önceki From-Botnet akış payı; From-Normal kaynakları."""
    b = pd.read_csv(path, usecols=["StartTime", "SrcAddr", "DstAddr", "Label"], dtype=str)
    t = pd.to_datetime(b["StartTime"], format="%Y/%m/%d %H:%M:%S.%f", errors="coerce")
    b["t"] = (t - pd.Timestamp("1970-01-01")).dt.total_seconds() - off_h * 3600
    lab = b["Label"].fillna("")
    fb = b[lab.str.contains("From-Botnet")]
    fnorm = b[lab.str.contains("From-Normal")]
    per = {}
    for ip, g in fb.groupby("SrcAddr"):
        ti = inf.get(ip, np.nan)
        per[ip] = dict(flows=int(len(g)), first_local=loc(g["t"].min(), off_h), last_local=loc(g["t"].max(), off_h),
                       share_before_infection=float((g["t"] < ti).mean()) if np.isfinite(ti) else None)
    return dict(rows=int(len(b)), unparsed_time=int(t.isna().sum()),
                label_top=lab.str.replace(r"^flow=", "", regex=True).str.split("-").str[:2].str.join("-").value_counts().head(8).to_dict(),
                from_botnet_sources=sorted(fb["SrcAddr"].unique().tolist()),
                from_botnet_sources_equal_bots=sorted(fb["SrcAddr"].unique().tolist()) == sorted(bots),
                from_botnet_per_bot=per,
                from_normal_sources=fnorm["SrcAddr"].value_counts().head(10).to_dict(),
                normal_list_in_from_normal=[ip for ip in normal if ip in set(fnorm["SrcAddr"])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("day", choices=sorted(SCEN))
    ap.add_argument("--binetflow", default=None)
    a = ap.parse_args()
    S = SCEN[a.day]
    off = S["utc_offset_h"]
    net = ipaddress.ip_network(S["net"])
    inf = {ip: to_utc(S["date"], h, off) for ip, h in S["infections"].items()}
    bots = sorted(inf)
    t_cut, t_stop = to_utc(S["date"], S["clean_until"], off), to_utc(S["date"], S["vm_stop"], off)
    assert t_cut < min(inf.values()) and max(inf.values()) < t_stop
    zp = ROOT / f"interim/zeek/ctu-13/{a.day}/parquet/conn.parquet"
    c = pq.read_table(zp, columns=["ts", "id.orig_h", "id.resp_h", "id.resp_p", "proto", "duration", "orig_bytes",
                                   "resp_bytes"]).to_pandas()
    n = len(c)
    A, B = c["id.orig_h"].astype(str), c["id.resp_h"].astype(str)
    t = c["ts"].to_numpy(float)
    t1 = t + c["duration"].fillna(0.0).to_numpy(float)
    imap = internal_map(pd.unique(pd.concat([A, B])), net)
    a_int, b_int = A.map(imap).to_numpy(bool), B.map(imap).to_numpy(bool)
    ia, ib = A.map(inf).to_numpy(float), B.map(inf).to_numpy(float)  # NaN: bot değil
    a_bot, b_bot = np.isfinite(ia), np.isfinite(ib)
    with np.errstate(invalid="ignore"):
        a_post = a_bot & (t >= ia) & (t <= t_stop)
        b_post = b_bot & (t >= ib) & (t <= t_stop)
        a_pre, b_pre = a_bot & (t < ia), b_bot & (t < ib)
    attack = a_post & ~b_int
    uncertain = (a_post | b_post) & ~attack
    cls = np.full(n, "benign", dtype=object)
    fam = np.full(n, "background", dtype=object)
    fam[(A.isin(S["normal"]) | B.isin(S["normal"])).to_numpy()] = "normal"
    fam[a_pre | b_pre] = "bot_pre"
    fam[(a_bot | b_bot) & (t > t_stop)] = "bot_post_stop"
    cls[uncertain], fam[uncertain] = "uncertain", "bot_internal_or_inbound"
    cls[attack], fam[attack] = "attack", "Neris"
    lab_dir = ROOT / "labels/final/ctu-13/zeek"
    lab_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"sid": np.arange(n), "cls": cls, "family": fam, "inferred": False}).to_parquet(lab_dir / f"{a.day}.parquet", index=False)

    # ---- epizodlar
    rows, warn = [], []
    for bot in bots:
        m = attack & (A.to_numpy() == bot)
        if not m.any():
            warn.append(f"{bot}: enfeksiyondan sonra saldırı akışı yok -> epizod yazılmadı")
            continue
        ts = np.sort(t[m])
        gap = float(np.diff(ts).max()) if len(ts) > 1 else 0.0
        if gap > 900:
            warn.append(f"{bot}: saldırı akışları arasında {gap:.0f} sn boşluk (> Δ = 900 sn)")
        rows.append(dict(dataset="ctu13", delta_s=900, day=a.day, group="Botnet", subject=bot, episode=1, start=inf[bot],
                         end=float(t1[m].max()), n_flows=int(m.sum()), first_attack_s=float(ts[0] - inf[bot]), max_gap_s=gap))
    E = pd.DataFrame(rows)
    ep_dir = ROOT / "labels/episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    E.to_parquet(ep_dir / "episodes_ctu13_d900.parquet", index=False)

    # ---- meta (değerlendirme betikleri okur)
    md = ROOT / "labels/ctu13"
    md.mkdir(parents=True, exist_ok=True)
    meta = dict(ds="ctu13", day=a.day, capture=S["capture"], net=S["net"], utc_offset_h=off, bots=bots, infections_utc=inf,
                t_cut=t_cut, t_stop=t_stop, normal=S["normal"], normal_weak=S["normal_weak"],
                note="epizod başı = README enfeksiyon anı; t_cut = README temiz dönem sonu (yerel 14:19)")
    (md / f"{a.day}_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))

    # ---- tutarlılık raporu
    rep = dict(flows=n, t_first_local=loc(np.nanmin(t), off), t_last_local=loc(np.nanmax(t), off),
               cls={k: int(v) for k, v in pd.Series(cls).value_counts().items()},
               family={k: int(v) for k, v in pd.Series(fam).value_counts().items()},
               internal_ips=dict(total=int(sum(imap.values())), as_originator=int(A[a_int].nunique()),
                                 as_responder_only=int(len(set(B[b_int]) - set(A[a_int])))),
               episodes=E.assign(start_local=E["start"].map(lambda v: loc(v, off)),
                                 end_local=E["end"].map(lambda v: loc(v, off))).drop(columns=["dataset", "delta_s"]).to_dict("records")
               if len(E) else [], warnings=warn, bots={})
    dport = c["id.resp_p"].to_numpy()
    for bot in bots:
        mo = A.to_numpy() == bot
        if not mo.any():
            rep["bots"][bot] = dict(flows_as_originator=0)
            continue
        first = float(t[mo].min())
        pre = mo & (t < inf[bot])
        post = mo & (t >= inf[bot]) & (t <= t_stop)
        h_pre = max((inf[bot] - first) / 3600.0, 1e-9)
        h_post = max((min(t_stop, np.nanmax(t)) - inf[bot]) / 3600.0, 1e-9)
        ext_pre = len(set(B.to_numpy()[pre & ~b_int]))
        ext_post = len(set(B.to_numpy()[post & ~b_int]))
        rep["bots"][bot] = dict(
            first_seen_local=loc(first, off), infection_local=loc(inf[bot], off),
            flows_per_h_pre=round(pre.sum() / h_pre, 1), flows_per_h_post=round(post.sum() / h_post, 1),
            ext_dst_per_h_pre=round(ext_pre / h_pre, 1), ext_dst_per_h_post=round(ext_post / h_post, 1),
            smtp_pre=int((pre & (dport == 25)).sum()), smtp_post=int((post & (dport == 25)).sum()),
            top_dport_post={str(k): int(v) for k, v in pd.Series(dport[post]).value_counts().head(6).items()},
            internal_contacts_post={k: int(v) for k, v in pd.Series(B.to_numpy()[post & b_int]).value_counts().head(5).items()})
    unc = pd.DataFrame({"other": np.where(a_bot, B, A), "port": dport})[uncertain]
    rep["uncertain_top_counterparts"] = {k: int(v) for k, v in unc["other"].value_counts().head(10).items()}
    rep["uncertain_top_ports"] = {str(k): int(v) for k, v in unc["port"].value_counts().head(10).items()}
    for h in S["normal"] + S["normal_weak"]:
        m = (A == h) | (B == h)
        rep.setdefault("normal_hosts", {})[h] = dict(flows=int(m.sum()), as_originator=int((A == h).sum()),
                                                     first_local=loc(t[m].min(), off) if m.any() else None,
                                                     last_local=loc(t[m].max(), off) if m.any() else None,
                                                     flows_after_cut=int((m.to_numpy() & (t > t_cut)).sum()))
    if a.binetflow:
        rep["binetflow"] = binetflow_check(a.binetflow, bots, S["normal"], off, inf)
    (md / f"{a.day}_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=float))
    summary(rep, E, off)
    print(f"rapor: {md / f'{a.day}_report.json'}")
    return 0


def summary(rep, E, off):
    """Kısa insan okunur özet (tutarlılık denetimi için)."""
    print(f"akış={rep['flows']:,}  yerel {rep['t_first_local']}–{rep['t_last_local']}  sınıf={rep['cls']}")
    print(f"aile={rep['family']}")
    print(f"iç IP: {rep['internal_ips']}")
    print("bot (ilk görülme | enfeksiyon | akış/sa önce→sonra | dış hedef/sa önce→sonra | SMTP önce→sonra | sonra en sık portlar"
          " | epizod sonu, ilk saldırı akışı gecikmesi sn, en büyük boşluk sn)")
    ep = E.set_index("subject") if len(E) else pd.DataFrame()
    for ip, b in rep["bots"].items():
        if "first_seen_local" not in b:
            print(f"  {ip}: akış başlatmamış")
            continue
        e = ep.loc[ip] if ip in ep.index else None
        es = f"{loc(e['end'], off)}, {e['first_attack_s']:.0f}, {e['max_gap_s']:.0f}" if e is not None else "EPİZOD YOK"
        print(f"  {ip} | {b['first_seen_local']} | {b['infection_local']} | {b['flows_per_h_pre']}→{b['flows_per_h_post']} | "
              f"{b['ext_dst_per_h_pre']}→{b['ext_dst_per_h_post']} | {b['smtp_pre']}→{b['smtp_post']} | {b['top_dport_post']} | {es}")
    print(f"yoksay (uncertain) karşı uçlar: {rep['uncertain_top_counterparts']}")
    print(f"yoksay portlar: {rep['uncertain_top_ports']}")
    for h, v in rep.get("normal_hosts", {}).items():
        print(f"  normal {h}: {v}")
    bf = rep.get("binetflow")
    if bf:
        print(f"binetflow: satır={bf['rows']:,} zaman_okunamayan={bf['unparsed_time']} etiket={bf['label_top']}")
        print(f"  From-Botnet kaynakları = bot listesi: {bf['from_botnet_sources_equal_bots']} ({len(bf['from_botnet_sources'])} kaynak)")
        for ip, v in bf["from_botnet_per_bot"].items():
            print(f"  {ip}: {v}")
        print(f"  From-Normal kaynakları: {bf['from_normal_sources']}")
    for w in rep["warnings"]:
        print(f"UYARI: {w}")


if __name__ == "__main__":
    sys.exit(main())
