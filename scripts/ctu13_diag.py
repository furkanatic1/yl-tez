#!/usr/bin/env python3
"""K69 CTU-13 pilotu — TEŞHİS (keşifsel; sonuçlar görüldükten sonra yazıldı): gürültülü Neris botları neden tespit edilmiyor?

Sorular:
  A. Bütçe eşiği nerede, botlar host sıralamasında nerede? (host başına en yüksek test skoru; 1 = en aykırı host)
  B. Eşiği tüketen host'lar kim? (alarm sayısı, hacim, iç/dış yön, eğitimde var mıydı)
  C. Bot pencereleri öznitelik uzayında ne kadar uçta? (bot medyanının bütün test pencerelerindeki yüzdelik sırası)
  D. Kalıcı–nadir kural: botların IRC/C2 çiftleri kalıcı ve nadir mi; kuralı tüketen arka plan host'ları
  E. Host-göreli skor (yalnız teşhis, dedektör DEĞİL): skor, host'un kendi doğrulama skorlarının medyan/MAD'ına göre
     standartlaştırılırsa botların host sıralaması değişiyor mu? (heterojenlik açıklaması sınanır)
Kullanım: .venv/bin/python -I scripts/ctu13_diag.py s09 [--runs ecod_s11,if_s11,ae_s11,dsvdd_s11,maxz_s11,rule_beacon_s11]
Çıktı: ekrana; /data/results/ctu13/<gün>_diag.json
"""
import argparse
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
FEAT = ["w_out_n", "w_in_n", "w_out_distinct_dst", "w_out_distinct_dport", "w_in_distinct_src", "w_out_new_dst",
        "w_out_noreply_ratio", "w_out_fwd_bytes", "w_dns_q", "w_tls_n", "b_ext_n_persist_rare", "b_ext_persist"]


def kind(h, t, meta):
    if h in meta["normal"]:
        return "normal"
    if h in meta["normal_weak"]:
        return "normal_weak"
    ti = meta["infections_utc"].get(h)
    if ti is not None:
        return "BOT" if t >= ti else "bot_pre"
    return "bg"


def load_windows(day):
    """train_detect.load_day ile aynı sıra (beacon birleştirme, sonra host + m_end sıralaması) -> 'row' anahtarı."""
    w = pq.read_table(ROOT / f"features/window/ctu-13/zeek/{day}_W300.parquet").to_pandas()
    sp = pd.read_parquet(ROOT / f"splits/ctu13/{day}/zeek/{day}_W300.parquet")
    w["split"] = sp["split"].to_numpy()
    b = pd.read_parquet(ROOT / f"features/beacon/ctu-13/zeek/{day}.parquet")
    keep = [c for c in b.columns if c.startswith("b_ext_")]
    w = w.merge(b[["m_host", "m_end"] + keep], on=["m_host", "m_end"], how="left")
    for c in ("b_ext_persist", "b_ext_n_persist", "b_ext_n_persist_rare"):
        w[c] = w[c].fillna(0.0)
    return w.sort_values(["m_host", "m_end"], kind="mergesort").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("day")
    ap.add_argument("--runs", default="ecod_s11,if_s11,ae_s11,dsvdd_s11,maxz_s11,rule_beacon_s11")
    a = ap.parse_args()
    meta = json.loads((ROOT / f"labels/ctu13/{a.day}_meta.json").read_text())
    inf = meta["infections_utc"]
    bots = meta["bots"]
    W = load_windows(a.day)
    W["kind"] = [kind(h, t, meta) for h, t in zip(W["m_host"], W["m_end"])]
    test = W[W["split"] == "test"]
    trn = W[W["split"] == "train"].groupby("m_host").size()
    out = dict(day=a.day, runs={})
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    # ---- C. bot pencerelerinin öznitelik yüzdelikleri (bütün test pencerelerine göre)
    botw = test[test["kind"] == "BOT"]
    print(f"== C. bot pencereleri (n={len(botw)}) medyanı ve bütün test pencerelerindeki yüzdelik sırası; arka plan host'larının "
          f"host başına medyanının p99'u")
    rows = []
    hmed = test[test["kind"] == "bg"].groupby("m_host")[FEAT].median()
    for c in FEAT:
        v = test[c].to_numpy(float)
        m = float(np.nanmedian(botw[c]))
        rows.append(dict(feat=c, bot_median=round(m, 3), pct_in_test=round(float(np.nanmean(v <= m)) * 100, 2),
                         bg_host_median_p99=round(float(np.nanquantile(hmed[c], 0.99)), 3),
                         bg_host_median_max=round(float(np.nanmax(hmed[c])), 3)))
    C = pd.DataFrame(rows)
    print(C.to_string(index=False))
    out["features"] = rows

    # ---- D. kural: IRC/C2 çiftleri ve kalıcı–nadir öznitelikleri
    f = pq.read_table(ROOT / f"features/flow/ctu-13/zeek/{a.day}.parquet",
                      columns=["m_kind", "m_cls", "m_a", "m_b", "m_dport", "m_t_start"]).to_pandas()
    f = f[(f["m_kind"] == "final") & (f["m_cls"] == "attack")]
    f["min"] = np.floor(f["m_t_start"] / 60).astype(int)
    pr = f.groupby(["m_a", "m_b", "m_dport"]).agg(flows=("min", "size"), minutes=("min", "nunique"),
                                                  span_min=("min", lambda s: s.max() - s.min() + 1)).reset_index()
    pr["active_share"] = (pr["minutes"] / pr["span_min"]).round(2)
    print("\n== D. bot başına en kalıcı 3 dış çift (saldırı akışları; aktif dakika / kapsanan dakika)")
    top = pr.sort_values(["m_a", "minutes"], ascending=[True, False]).groupby("m_a").head(3)
    print(top.to_string(index=False))
    pops = f.groupby(["m_b", "m_dport"])["m_a"].nunique().sort_values(ascending=False).head(8)
    print("\nbotların ortak hedefleri (hedef, port -> bot sayısı):", {f"{k[0]}:{k[1]}": int(v) for k, v in pops.items()})
    bb = botw.groupby("m_host")[["b_ext_n_persist_rare", "b_ext_persist", "b_ext_n_persist"]].max()
    print("\nbot başına enfeksiyon sonrası en büyük değerler:\n" + bb.round(3).to_string())
    bgr = test[test["kind"] == "bg"].groupby("m_host")["b_ext_n_persist_rare"].max().sort_values(ascending=False).head(8)
    print("arka planda en çok kalıcı–nadir çifti olan host'lar (max):", bgr.round(1).to_dict())
    out["rule_pairs_top"] = top.to_dict("records")

    # ---- A, B, E: koşu başına
    for rk in a.runs.split(","):
        rd = ROOT / f"results/runs/ctu13_{a.day}_zeek_W300_{rk}"
        if not (rd / "scores_test.parquet").exists():
            print(f"\n(yok: {rd.name})")
            continue
        rep = json.loads((rd / "report.json").read_text())
        thr = float(rep["thresholds"]["5.0"])
        sc = pd.read_parquet(rd / "scores_test.parquet")[["row", "t", "h1", "score"]]
        sv = pd.read_parquet(rd / "scores_val.parquet")[["t", "h1", "score"]]
        sc["kind"] = [kind(h, t, meta) for h, t in zip(sc["h1"], sc["t"])]
        # A: host başına en yüksek skor; botlar için yalnız enfeksiyon sonrası
        post = sc[(sc["kind"] == "BOT")]
        nonbot = sc[~sc["h1"].isin(bots)]
        hmax = pd.concat([nonbot.groupby("h1")["score"].max(), post.groupby("h1")["score"].max()]).sort_values(ascending=False)
        rank = {b: int((hmax > hmax.get(b, -np.inf)).sum()) + 1 for b in bots}
        n_above = int((nonbot.groupby("h1")["score"].max() >= thr).sum())
        q = np.nanquantile(sc["score"], [0.5, 0.99, 0.999])
        print(f"\n== {rd.name}: eşik(B=5)={thr:.4g}  test skor p50/p99/p999={q[0]:.3g}/{q[1]:.3g}/{q[2]:.3g}  "
              f"eşiği aşan bot dışı host={n_above}  host sayısı={len(hmax)}")
        print("   A. bot host sırası (1 = en aykırı; enfeksiyon sonrası en yüksek skor):", rank)
        bmax = post.groupby("h1")["score"].max()
        print("   bot en yüksek skor / eşik:", (bmax / thr).round(3).to_dict())
        # B: eşiği tüketen host'lar
        ex = sc[sc["score"] >= thr].groupby("h1").size().sort_values(ascending=False).head(8)
        tf = test.groupby("m_host")[["w_out_n", "w_in_n", "w_out_distinct_dst", "w_in_distinct_src", "b_ext_n_persist_rare"]].median()
        B = pd.DataFrame({"exceed_min": ex}).join(tf, how="left")
        B["kind"] = [kind(h, np.inf, meta) if h not in bots else "bot" for h in B.index]
        B["train_rows"] = trn.reindex(B.index).fillna(0).astype(int).to_numpy()
        print("   B. eşiği en çok aşan host'lar (test dakikası; öznitelikler: host'un test medyanı)")
        print("   " + B.round(1).to_string().replace("\n", "\n   "))
        # E: host-göreli skor (teşhis)
        g = sv.groupby("h1")["score"]
        med, mad = g.median(), (g.apply(lambda s: np.median(np.abs(s - np.median(s)))) * 1.4826)
        cnt = g.size()
        ok = cnt[cnt >= 10].index
        delta = float(np.nanmedian(mad[ok][mad[ok] > 0])) if (mad[ok] > 0).any() else 1e-9
        s2 = sc[sc["h1"].isin(ok)].copy()
        s2["r"] = (s2["score"] - s2["h1"].map(med)) / (s2["h1"].map(mad) + delta)
        p2, n2 = s2[s2["kind"] == "BOT"], s2[~s2["h1"].isin(bots)]
        hm2 = pd.concat([n2.groupby("h1")["r"].max(), p2.groupby("h1")["r"].max()]).sort_values(ascending=False)
        rank2 = {b: (int((hm2 > hm2[b]).sum()) + 1 if b in hm2.index else None) for b in bots}
        print(f"   E. host-göreli skorla bot sırası (teşhis; {len(hm2)} host, doğrulamada >= 10 pencere):", rank2)
        out["runs"][rd.name] = dict(thr=thr, rank=rank, n_nonbot_above=n_above, n_hosts=int(len(hmax)),
                                    bot_max_over_thr=(bmax / thr).round(4).to_dict(), top_exceed=B.reset_index().to_dict("records"),
                                    rank_host_relative=rank2)
    od = ROOT / "results/ctu13"
    od.mkdir(parents=True, exist_ok=True)
    (od / f"{a.day}_diag.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str))
    print(f"\n-> {od / f'{a.day}_diag.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
