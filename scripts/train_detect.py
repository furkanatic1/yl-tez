#!/usr/bin/env python3
"""Eğit + skorla (ANALYSIS_PLAN §5–§7). Pilot modunda SADECE train/val kullanılır (§11.1); test skorlaması plan
dondurulana (git tag analysis-plan-v1) kadar reddedilir.

Kullanım:
  uv run python -I scripts/train_detect.py <cic2017|cic2018> <fold> <zeek|nfstream> <flow|window> <if|ecod|ae|lstm|maxz>
         [--W 300] [--L 30] [--seed 11] [--beacon ext|none|naive|both] [--mode pilot|full] [--tag ...]
Katlar: cic2017 -> f17; cic2018 -> fold1 | fold2.
K65 (keşifsel, sapma kaydı 2026-12-12):
  --common            pencere bağlamında sensöre özgü DNS/TLS sütunları atılır (B9; iki sensörde adça ortak 23 öznitelik kalır;
                      bayt sayıları ve servis etiketleri sensöre göre farklı tanımlıdır, makale §4)
  --test-variants a=kök,b=kök  aynı model ek test kökleriyle skorlanır (B6 C2 inceltme); her biri <run_id>__<ad> dizinine
  dedektör aeseq      son L pencere düzleştirilerek yoğun otomatik kodlayıcıya verilir (B8)
  dedektör rule_*     kural tabanlı güvenlik göstergeleri, ham öznitelikten skor (B10): rule_fail, rule_fanout, rule_beacon,
                      rule_period (--beacon both gerekir)
  kat <kat>_nx        etiket destekli dışlama olmadan bölmeler (B7; make_splits --no-exclusion --suffix _nx)
  --last-step         (V23) sekans dedektörlerinde ikinci skorlama: yalnız son pencerenin hatası; <run_id>__last
  dedektör dsvdd      (V24) Deep SVDD
  --host-rel          (K69 B11, keşifsel) host-göreli skor: taban = host'un eğitim skorlarının medyanı / MAD'ı;
                      eşikler doğrulamada yeniden ayarlanır; <run_id>__hrel (yalnız pencere, sekans dışı dedektörler)
Çıktı: /data/results/runs/<run_id>/ {config.json, report.json, scores_val.parquet, [scores_test.parquet]}
"""
import os

# K51: MKL'nin (PyTorch içine gömülü) VML çekirdeği AVX'siz işlemcide (X5650) zaman zaman AVX-512 kod yolu
# (mkl_vml_kernel_sSqrt_Z0HAynn, vstmxcsr -> SIGILL) çalıştırıyor. MKL kod yolu SSE4.2 ile sınırlanır (torch içe
# aktarılmadan ÖNCE) + dağıtıcı tek iş parçacığında ısıtılır (detectors._torch_setup).
os.environ.setdefault("MKL_ENABLE_INSTRUCTIONS", "SSE4_2")

import argparse
import ipaddress
import json
import pathlib
import resource
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = pathlib.Path(os.environ.get("YL_DATA", "/data"))
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from yltez.prep import Prep  # noqa: E402
from yltez import detectors  # noqa: E402
from yltez.evaluate import alarm_events, calibrate_threshold, val_hours, validation_support  # noqa: E402
from yltez.xai_faith import deletion_test  # noqa: E402

NETS = {"cic2017": ipaddress.ip_network("192.168.10.0/24"), "cic2018": ipaddress.ip_network("172.31.64.0/18"),
        "ctu13": ipaddress.ip_network("147.32.0.0/16")}
DSDIR = {"cic2017": "cic-ids2017", "cic2018": "cse-cic-ids2018", "ctu13": "ctu-13"}  # K69: CTU-13 dış doğrulama
FOLDS = {("cic2017", "f17"): (["Monday-WorkingHours"], ["Tuesday-WorkingHours", "Wednesday-workingHours",
                                                       "Thursday-WorkingHours", "Friday-WorkingHours"]),
         ("cic2018", "fold1"): (["Wednesday-28-02-2018"], ["Thursday-01-03-2018"]),
         ("cic2018", "fold2"): (["Wednesday-28-02-2018", "Thursday-01-03-2018"], ["Friday-02-03-2018"]),
         # plan §10 madde 9 (LODO): Thu + Fri benign ile eğit, Wed'de test (3 Infiltration epizodu)
         ("cic2018", "lodo"): (["Thursday-01-03-2018", "Friday-02-03-2018"], ["Wednesday-28-02-2018"]),
         # günler arası kalibrasyon (§11.7 A4): Wed ile eğit, eşik Thu benign'inde ayrıca ayarlanır (cal.json), Fri'de test
         ("cic2018", "xcal"): (["Wednesday-28-02-2018"], ["Friday-02-03-2018"])}
# K69: CTU-13 Senaryo 9 — eğitim/doğrulama ve test aynı gün; zaman kesimi bölme dosyalarında (ctu13_splits.py)
FOLDS[("ctu13", "s09")] = (["s09"], ["s09"])
CAL_DAYS = {("cic2018", "xcal"): ["Thursday-01-03-2018"]}


def base_fold(fold):
    """Güvenlik payı duyarlılığı katları (ör. fold1_g30) ana katın günlerini kullanır; bölmeler kendi dizininde."""
    return fold.split("_g")[0].split("_nx")[0]
BUDGETS = (1.0, 5.0, 20.0)
REFRACTORY = 300.0
TRAIN_CAP = 1_000_000
SEQ_DETS = ("lstm", "aeseq")
RULES = ("rule_fail", "rule_fanout", "rule_beacon", "rule_period")
SENSOR_SPECIFIC = ("w_dns_q", "w_dns_nx_ratio", "w_dns_qent_mean", "w_tls_n", "w_tls_nosni_ratio")  # B9 (K65)


def rule_score(F, name):
    """B10 (K65): kural tabanlı güvenlik göstergeleri; ham (dönüştürülmemiş) pencere özniteliklerinden skor."""
    need = {"rule_fail": ("w_out_n", "w_out_noreply_ratio"), "rule_fanout": ("w_out_distinct_dst", "w_out_distinct_dport"),
            "rule_beacon": ("b_ext_n_persist_rare", "b_ext_persist"), "rule_period": ("b_best_score", "b_n_periodic")}[name]
    miss = [c for c in need if c not in F.columns]
    if miss:
        raise SystemExit(f"HATA: {name} için sütun yok: {miss} (rule_period için --beacon both)")
    g = {c: pd.to_numeric(F[c], errors="coerce").fillna(0.0).to_numpy(float) for c in need}
    if name == "rule_fail":      # 5 dk'daki yanıtsız giden bağlantı sayısı (tarama göstergesi)
        return g["w_out_n"] * g["w_out_noreply_ratio"]
    if name == "rule_fanout":    # yatay / dikey yayılma: farklı hedef ya da farklı hedef port sayısının büyüğü
        return np.maximum(g["w_out_distinct_dst"], g["w_out_distinct_dport"])
    if name == "rule_beacon":    # kalıcı ve nadir dış hedef sayısı (eşitlikte en kalıcı çiftin kalıcılığı)
        return g["b_ext_n_persist_rare"] + 0.01 * g["b_ext_persist"]
    return g["b_best_score"] + 1e-3 * g["b_n_periodic"]  # rule_period: klasik IAT periyodikliği


def dsdir(ds):
    return DSDIR[ds]


def internal_map(ips, net):
    m = {}
    for ip in ips:
        try:
            a = ipaddress.ip_address(ip)
            m[ip] = a.version == 4 and a in net
        except ValueError:
            m[ip] = False
    return m


def load_day(a, day, root=None):
    """root verilirse (K65 B6 test varyantı) pencere ve beacon öznitelikleri o kökten okunur, bütün satırlar 'test'."""
    d = dsdir(a.ds)
    sp_dir = ROOT / f"splits/{a.ds}/{a.fold}/{a.sensor}"
    froot = pathlib.Path(root) if root is not None else ROOT
    if a.context == "flow":
        df = pq.read_table(ROOT / f"features/flow/{d}/{a.sensor}/{day}.parquet").to_pandas()
        sp = pd.read_parquet(sp_dir / f"{day}_flow.parquet")
        df["split"] = sp["split"].to_numpy()
        df = df[df["m_keep"] & (df["m_cls"] != "excluded_file")]
        imap = internal_map(pd.unique(pd.concat([df["m_a"], df["m_b"]])), NETS[a.ds])
        ia, ib = df["m_a"].map(imap).to_numpy(), df["m_b"].map(imap).to_numpy()
        h1 = np.where(ia, df["m_a"], np.where(ib, df["m_b"], None))
        h2 = np.where(ia & ib, df["m_b"], None)
        meta = pd.DataFrame({"day": day, "row": df.index.to_numpy(), "t": df["m_t_export"].to_numpy(), "h1": h1, "h2": h2,
                             "cls": df["m_cls"].to_numpy(), "split": df["split"].to_numpy()})
        feats = df[[c for c in df.columns if c.startswith(("f_", "c_"))]].reset_index(drop=True)
        if getattr(a, "dport", False):  # hedef port ablasyonu (plan §3): kategorik öznitelik olarak (top-20 + diğer)
            feats["c_dport"] = df["m_dport"].astype(str).to_numpy()
        return meta.reset_index(drop=True), feats
    w = pq.read_table(froot / f"features/window/{d}/{a.sensor}/{day}_W{a.W}.parquet").to_pandas()
    if root is None:
        sp = pd.read_parquet(sp_dir / f"{day}_W{a.W}.parquet")
        w["split"] = sp["split"].to_numpy()
    else:
        w["split"] = "test"
    bp = froot / f"features/beacon/{d}/{a.sensor}/{day}.parquet"
    if a.beacon != "none" and not bp.is_file():  # Y8: istenen beacon öznitelikleri yoksa sessizce devam etme
        raise FileNotFoundError(f"beacon öznitelikleri yok: {bp} (--beacon {a.beacon})")
    if a.beacon != "none":
        b = pd.read_parquet(bp)
        keep = {"ext": [c for c in b.columns if c.startswith("b_ext_")],
                "naive": ["b_best_score", "b_best_med_iat", "b_best_cv", "b_best_n", "b_n_periodic"],
                "both": [c for c in b.columns if c.startswith("b_")]}[a.beacon]
        w = w.merge(b[["m_host", "m_end"] + keep], on=["m_host", "m_end"], how="left")
        for c in keep:
            if c in ("b_ext_persist", "b_ext_n_persist", "b_ext_n_persist_rare", "b_best_score", "b_n_periodic"):
                w[c] = w[c].fillna(0.0)
    w = w.sort_values(["m_host", "m_end"], kind="mergesort").reset_index(drop=True)
    meta = pd.DataFrame({"day": day, "row": np.arange(len(w)), "t": w["m_end"].astype(float).to_numpy(), "h1": w["m_host"].to_numpy(),
                         "h2": None, "cls": np.where(w["m_attack_n"] > 0, "attack", "benign"), "split": w["split"].to_numpy(),
                         "attack_n": w["m_attack_n"].to_numpy()})
    feats = w[[c for c in w.columns if c.startswith(("w_", "b_"))]]
    if getattr(a, "common", False):  # B9 (K65): yalnız iki sensörde aynı tanımlı öznitelikler
        feats = feats.drop(columns=[c for c in SENSOR_SPECIFIC if c in feats.columns])
    return meta, feats


def seq_index(meta, L):
    """Her satır için aynı gün + aynı host'un önceki L-1 satırıyla birlikte sekans başlangıç indeksi (yetersizse -1).
    Satırlar gün içinde (host, m_end) sıralı ve host'un dakikaları kesintisiz (K37 ızgarası) varsayılır."""
    key = (meta["day"].astype(str) + "|" + meta["h1"].astype(str)).to_numpy()
    first = np.r_[0, np.flatnonzero(key[1:] != key[:-1]) + 1]
    grp_start = np.repeat(first, np.diff(np.r_[first, len(meta)]))
    s = np.arange(len(meta)) - (L - 1)
    start = np.where(s >= grp_start, s, -1)
    return start


def build_seq(X, idx_end, start, L):
    out = np.empty((len(idx_end), L, X.shape[1]), dtype=np.float32)
    for k, i in enumerate(idx_end):
        out[k] = X[start[i]:i + 1]
    return out


def tie_eps(scores):
    """Eşitlik bozma büyüklüğü: skor aralığının 1e-9'u (float64'te temsil edilebilir; 1e-9'dan yakın skorlar pratikte eşit)."""
    f = scores[np.isfinite(scores)]
    rng_ = float(f.max() - f.min()) if len(f) else 0.0
    return 1e-9 * rng_ if rng_ > 0 else 1e-9


HREL_MIN = 10  # K69 B11: host tabanı için en az eğitim satırı (altı havuzlanmış taban)


def host_rel_fit(h, s):
    """B11: host başına taban (medyan, 1,4826·MAD) EĞİTİM skorlarından; < HREL_MIN satırlı host'lar havuzlanmış taban;
    delta = uygun host'ların pozitif MAD'larının medyanı (boşta host'larda sıfıra bölmeyi önler)."""
    d = pd.DataFrame({"h": np.asarray(h, dtype=object), "s": np.asarray(s, dtype=float)})
    d = d[np.isfinite(d["s"].to_numpy())]
    med = d.groupby("h")["s"].median()
    mad = (d["s"] - d["h"].map(med)).abs().groupby(d["h"]).median() * 1.4826
    n = d.groupby("h").size()
    ok = n[n >= HREL_MIN].index
    pos = mad.reindex(ok)
    pos = pos[pos > 0]
    gmed = float(d["s"].median())
    gmad = float((d["s"] - gmed).abs().median() * 1.4826)
    delta = float(pos.median()) if len(pos) else (gmad if gmad > 0 else 1e-12)
    return dict(med=med.reindex(ok).to_dict(), mad=mad.reindex(ok).to_dict(), gmed=gmed, gmad=gmad, delta=delta,
                n_hosts=int(len(ok)), n_pooled=int(len(n) - len(ok)))


def host_rel_apply(b, h, s):
    hs = pd.Series(np.asarray(h, dtype=object))
    med = hs.map(b["med"]).fillna(b["gmed"]).to_numpy(float)
    mad = hs.map(b["mad"]).fillna(b["gmad"]).to_numpy(float)
    return (np.asarray(s, dtype=float) - med) / (mad + b["delta"])


XAI_TOP, XAI_ATT = 1000, 1000


def write_xai(a, det, prep, tm, Xt, thr, od, st=None, base=None):
    """AS5 (K57): açıklanan örnekler = B=5 eşiğini aşan en yüksek skorlu XAI_TOP test örneği ∪ sabit tohumla (0) seçilen
    XAI_ATT saldırı örneği (tohumlar arası aynı örnekler -> kararlılık). Çıktı: xai.parquet (meta + öznitelik başına katkı)."""
    s = tm["score"].to_numpy(float)
    ok = np.isfinite(s)
    alarm = np.flatnonzero(ok & (s >= float(thr["5.0"])))
    top = alarm[np.argsort(-s[alarm])][:XAI_TOP]
    att = np.flatnonzero(ok & (tm["cls"].to_numpy() == "attack"))
    if len(att) > XAI_ATT:
        att = np.sort(np.random.default_rng(0).choice(att, XAI_ATT, replace=False))
    idx = np.unique(np.r_[top, att]).astype(int)
    if not len(idx):
        return
    t0 = time.time()
    Xe = build_seq(Xt, idx, st, a.L) if st is not None else Xt[idx]
    E = det.explain(Xe)
    names = list(prep.columns_)
    out = tm.iloc[idx][["day", "row", "t", "h1", "cls", "score"]].reset_index(drop=True)
    out["set"] = np.where(np.isin(idx, top), "alarm", "") + np.where(np.isin(idx, att), "+attack", "")
    if base is not None:  # K61: açıklama sadakati (silme testi; eğitim medyanına çekme, rastgele k ile kıyas)
        F = deletion_test(det.score, Xe, E, base, thr=float(thr["5.0"]))
        out = out.assign(thr5=float(thr["5.0"]), **{f"fd_{k}": v for k, v in F.items()})
    out = pd.concat([out, pd.DataFrame(E.astype(np.float32), columns=[f"x__{n}" for n in names])], axis=1)
    out.to_parquet(od / "xai.parquet", index=False)
    print(f"xai: {len(idx)} örnek, {E.shape[1]} öznitelik, {time.time() - t0:.1f} sn", file=sys.stderr, flush=True)


def plan_frozen():
    # Sadece sentetik birim testleri için: veri kökü /data DEĞİLSE ve açıkça istenmişse kilit aşılabilir.
    if ROOT != pathlib.Path("/data") and os.environ.get("YL_TEST_ALLOW_FULL") == "1":
        return True
    r = subprocess.run(["git", "-C", str(REPO), "tag", "-l", "analysis-plan-v1"], capture_output=True, text=True)
    return r.stdout.strip() == "analysis-plan-v1"


def main():
    ap = argparse.ArgumentParser()
    for n in ("ds", "fold", "sensor", "context", "det"):
        ap.add_argument(n)
    ap.add_argument("--W", type=int, default=300)
    ap.add_argument("--L", type=int, default=30)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--beacon", default="ext", choices=["ext", "none", "naive", "both"])
    ap.add_argument("--mode", default="pilot", choices=["pilot", "full"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--epochs", type=int, default=50, help="AE/LSTM epoch tabanı (K50 küçük veri kuralı ayrıca uygulanır)")
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--dport", action="store_true", help="hedef port ablasyonu (yalnız akış)")
    ap.add_argument("--xai", action="store_true", help="AS5: test alarmları + örneklem için öznitelik katkıları (xai.parquet)")
    ap.add_argument("--common", action="store_true", help="K65 B9: sensöre özgü DNS/TLS pencere sütunları atılır")
    ap.add_argument("--test-variants", default="", help="K65 B6: ad=kök[,ad=kök] ek test kökleri (yalnız pencere)")
    ap.add_argument("--last-step", action="store_true", help="K65 V23: sekans dedektöründe son pencere skoruyla kardeş koşu")
    ap.add_argument("--host-rel", action="store_true", help="K69 B11: host-göreli skorla kardeş koşu <run_id>__hrel")
    a = ap.parse_args()
    is_rule = a.det in RULES
    is_seq = a.det in SEQ_DETS
    if (is_rule or a.common or a.test_variants) and a.context != "window":
        sys.exit("HATA: --common, --test-variants ve rule_* yalnız pencere bağlamında.")
    if a.xai and a.ds == "ctu13":
        sys.exit("HATA: --xai ctu13 için kapalı (test satırları süzülüyor; indeks hizası).")
    if a.xai and (is_rule or a.det in ("aeseq", "dsvdd")):
        sys.exit("HATA: --xai rule_*, aeseq ve dsvdd için tanımlı değil.")
    if a.host_rel and (a.context != "window" or is_seq):
        sys.exit("HATA: --host-rel yalnız pencere bağlamında ve sekans dışı dedektörlerde.")
    if a.last_step and not is_seq:
        sys.exit("HATA: --last-step yalnız sekans dedektörlerinde (lstm, aeseq).")
    if a.mode == "full" and not plan_frozen():
        sys.exit("HATA: test skorlaması için analiz planı dondurulmalı (git tag analysis-plan-v1).")
    if is_seq and a.context != "window":
        sys.exit("HATA: LSTM-AE / aeseq sadece pencere bağlamında (K5).")
    trainval, test = FOLDS[(a.ds, base_fold(a.fold))]
    cal_days = CAL_DAYS.get((a.ds, base_fold(a.fold)), [])
    ctx = "flow" if a.context == "flow" else f"W{a.W}" + (f"L{a.L}" if is_seq else "")
    run_id = f"{a.ds}_{a.fold}_{a.sensor}_{ctx}_{a.det}_s{a.seed}" + (f"_b{a.beacon}" if a.context == "window" and a.beacon != "ext" else "") + (f"_{a.tag}" if a.tag else "")
    od = ROOT / "results/runs" / run_id
    od.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    parts = [load_day(a, d) for d in trainval]
    meta = pd.concat([p[0] for p in parts], ignore_index=True)
    feats = pd.concat([p[1] for p in parts], ignore_index=True)
    tr = meta["split"].eq("train").to_numpy()
    va = meta["split"].eq("val").to_numpy()
    rng = np.random.default_rng(a.seed)
    tr_idx = np.flatnonzero(tr)
    if a.context == "flow" and len(tr_idx) > TRAIN_CAP:
        tr_idx = np.sort(rng.choice(tr_idx, TRAIN_CAP, replace=False))
    prep = Prep().fit(feats.iloc[tr_idx])
    X = prep.transform(feats).to_numpy(dtype=np.float32)
    t_load = time.time() - t0
    det = None if is_rule else detectors.make(a.det, a.seed, epochs=a.epochs, patience=a.patience)
    va_idx = np.flatnonzero(va)
    t1 = time.time()
    flat = (lambda Z: Z.reshape(len(Z), -1)) if a.det == "aeseq" else (lambda Z: Z)  # B8: sekansı düzleştir
    if is_rule:  # B10: eğitim yok; skor ham öznitelikten
        s_all = rule_score(feats, a.det)
        t_fit = 0.0
        t2 = time.time()
        s_val = s_all[va_idx]
    elif is_seq:
        start = seq_index(meta, a.L)
        # K47: eğitim sekansının BÜTÜN geçmişi train bölmesinde olmalı (val/purged/excluded/saldırı penceresi girmez)
        not_tr = np.r_[0, np.cumsum(~meta["split"].eq("train").to_numpy())]
        s0 = start[tr_idx]
        tr_idx = tr_idx[(s0 >= 0) & (not_tr[tr_idx + 1] - not_tr[np.maximum(s0, 0)] == 0)]
        va_idx = va_idx[start[va_idx] >= 0]
        det.fit(flat(build_seq(X, tr_idx, start, a.L)), flat(build_seq(X, va_idx, start, a.L)))
        t_fit = time.time() - t1
        t2 = time.time()
        s_val = det.score(flat(build_seq(X, va_idx, start, a.L)))
        if a.last_step:  # K65 V23: aynı model, yalnız son pencerenin hatası
            s_val_last = det.score_last(flat(build_seq(X, va_idx, start, a.L)), a.L)
    else:
        det.fit(X[tr_idx], X[va_idx])
        t_fit = time.time() - t1
        t2 = time.time()
        s_val = det.score(X[va_idx])
    t_score = time.time() - t2
    hrel = None
    if a.host_rel:  # K69 B11: taban yalnız eğitim satırlarının ham skorlarından (doğrulama ve test girmez)
        s_tr = s_all[tr_idx] if is_rule else np.concatenate(
            [det.score(X[tr_idx[i:i + 200000]]) for i in range(0, len(tr_idx), 200000)])
        hrel = host_rel_fit(meta["h1"].to_numpy()[tr_idx], s_tr)
        del s_tr
    eps = tie_eps(s_val)
    s_val = s_val + eps * np.random.default_rng(a.seed + 1000).random(len(s_val))
    mv = meta.iloc[va_idx].copy()
    mv["score"] = s_val
    mv_cal, hours, _sup = validation_support(mv, a.context, a.W)  # K55 + K73: blok tabanlı süre, kayıtlar aynı destekten
    thr, ev_rate = {}, {}
    for B in BUDGETS:
        th = calibrate_threshold(mv_cal, budget=B, hours=hours, refractory=REFRACTORY)
        thr[str(B)] = th
        ev_rate[str(B)] = len(alarm_events(mv_cal, th, REFRACTORY)) / hours
    mv.drop(columns=[c for c in ("split",) if c in mv]).to_parquet(od / "scores_val.parquet", index=False)
    if a.last_step:  # K65 V23: son pencere skoruyla eşikler doğrulamada yeniden kalibre edilir
        eps_last = tie_eps(s_val_last)
        mv_last = meta.iloc[va_idx].copy()
        mv_last["score"] = s_val_last + eps_last * np.random.default_rng(a.seed + 1000).random(len(s_val_last))
        thr_last = {str(B): calibrate_threshold(mv_last, budget=B, hours=hours, refractory=REFRACTORY) for B in BUDGETS}
        ev_last = {B: len(alarm_events(mv_last, th, REFRACTORY)) / hours for B, th in thr_last.items()}
    if hrel is not None:  # K69 B11: host-göreli skorla eşikler doğrulamada yeniden ayarlanır
        r_val = host_rel_apply(hrel, mv["h1"].to_numpy(), mv["score"].to_numpy(float))
        eps_rel = tie_eps(r_val)
        mv_rel = mv.copy()
        mv_rel["score"] = r_val + eps_rel * np.random.default_rng(a.seed + 5000).random(len(r_val))
        thr_rel = {str(B): calibrate_threshold(mv_rel, budget=B, hours=hours, refractory=REFRACTORY) for B in BUDGETS}
        ev_rel = {B: len(alarm_events(mv_rel, th, REFRACTORY)) / hours for B, th in thr_rel.items()}
    rep = dict(run_id=run_id, mode=a.mode, train_n=int(len(tr_idx)), val_n=int(len(va_idx)), d_features=int(X.shape[1]),
               dropped_cols=prep.dropped, presence_cols=prep.presence, val_hours=hours, thresholds=thr,
               val_events_per_hour=ev_rate, t_load_s=round(t_load, 1), t_fit_s=round(t_fit, 1), t_score_val_s=round(t_score, 1),
               score_val_per_s=round(len(va_idx) / max(t_score, 1e-9)), peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
               epochs_run=getattr(det, "epochs_run", None), max_epochs=getattr(det, "max_epochs", None),
               patience=getattr(det, "patience_eff", None),
               mkl_instructions=os.environ.get("MKL_ENABLE_INSTRUCTIONS"),
               torch_version=(sys.modules["torch"].__version__ if "torch" in sys.modules else None),
               val_loss_history=[round(v, 6) for v in getattr(det, "history", [])] or None, tie_eps=eps,
               val_score_q=dict(zip(["p50", "p99", "p999"], [float(np.quantile(s_val, q)) for q in (0.5, 0.99, 0.999)])))
    xai_base = None
    if a.xai:  # K61: silme testi taban değeri = eğitim satırlarının medyanı (dönüştürülmüş uzay; en çok 100 bin satır)
        bi = np.random.default_rng(a.seed + 4000).choice(tr_idx, min(len(tr_idx), 100000), replace=False)
        xai_base = np.nanmedian(X[np.sort(bi)], axis=0)
    if a.mode == "full":
        # bellek: eğitim/doğrulama tablolarını test yüklenmeden önce bırak (2018 akış tepe RSS ~40 GB)
        del feats, X, meta, mv
        import gc
        gc.collect()
        if cal_days:  # §11.7 A4: ertesi günün benign'inde eşik (aynı model); report.json eşikleri aynı gün doğrulamadan kalır
            cp = [load_day(a, d) for d in cal_days]
            cm = pd.concat([p[0] for p in cp], ignore_index=True)
            cf = pd.concat([p[1] for p in cp], ignore_index=True)
            Xc = prep.transform(cf).to_numpy(dtype=np.float32)
            ci = np.flatnonzero(cm["split"].eq("cal").to_numpy())
            if is_rule:
                s_cal = rule_score(cf, a.det)[ci]
            elif is_seq:
                stc = seq_index(cm, a.L)
                ci = ci[stc[ci] >= 0]
                s_cal = np.concatenate([det.score(flat(build_seq(Xc, ci[i:i + 50000], stc, a.L))) for i in range(0, len(ci), 50000)]) \
                    if len(ci) else np.array([])
            else:
                s_cal = det.score(Xc[ci])
            mc = cm.iloc[ci].copy()
            mc["score"] = s_cal + eps * np.random.default_rng(a.seed + 3000).random(len(s_cal))
            c_hours = float(mc.groupby("day")["t"].agg(lambda t: (t.max() - t.min()) / 3600.0).sum())
            cthr = {str(B): calibrate_threshold(mc, budget=B, hours=c_hours, refractory=REFRACTORY) for B in BUDGETS}
            cev = {B: len(alarm_events(mc, t, REFRACTORY)) / c_hours for B, t in cthr.items()}
            (od / "cal.json").write_text(json.dumps(dict(cal_days=cal_days, hours=c_hours, n=int(len(mc)), thresholds=cthr,
                                                         events_per_hour=cev, thresholds_val=thr), indent=1))
            rep["cal"] = dict(hours=c_hours, n=int(len(mc)), thresholds=cthr)
            del cp, cm, cf, Xc, mc
            gc.collect()
        t3 = time.time()

        def score_test(days, root=None):
            tp = [load_day(a, d, root) for d in days]
            m_ = pd.concat([p[0] for p in tp], ignore_index=True)
            f_ = pd.concat([p[1] for p in tp], ignore_index=True)
            X_ = None if is_rule else prep.transform(f_).to_numpy(dtype=np.float32)
            st_ = None
            if is_rule:
                s_ = rule_score(f_, a.det)
            elif is_seq:
                st_ = seq_index(m_, a.L)
                ok_ = np.flatnonzero(st_ >= 0)
                s_ = np.full(len(m_), np.nan)
                for i in range(0, len(ok_), 50000):
                    ch = ok_[i:i + 50000]
                    s_[ch] = det.score(flat(build_seq(X_, ch, st_, a.L)))
            else:
                s_ = det.score(X_)
            m_["score"] = s_ + eps * np.random.default_rng(a.seed + 2000).random(len(s_))
            return m_, X_, st_

        tm, Xt, st = score_test(test)
        # K69: aynı günde eğitim + test (ctu13) -> yalnız test bölmesi kaydedilir; ana veri kümelerinde test günlerinin
        # bütün satırları "test" (make_splits) olduğundan bu süzgeç onlarda etkisizdir. Sekans geçmişi süzgeçten önce kurulur.
        keep_t = tm["split"].eq("test").to_numpy()
        tm.loc[keep_t].drop(columns=["split"]).to_parquet(od / "scores_test.parquet", index=False)
        if a.last_step:  # K65 V23: test günlerinde son pencere skoru
            ok_ = np.flatnonzero(st >= 0)
            sl_ = np.full(len(tm), np.nan)
            for i in range(0, len(ok_), 50000):
                ch = ok_[i:i + 50000]
                sl_[ch] = det.score_last(flat(build_seq(Xt, ch, st, a.L)), a.L)
            tm_last = tm.copy()
            tm_last["score"] = sl_ + eps_last * np.random.default_rng(a.seed + 2000).random(len(sl_))
        if hrel is not None:  # K69 B11: test skorları aynı tabanla
            tm_rel = tm.copy()
            r_t = host_rel_apply(hrel, tm["h1"].to_numpy(), tm["score"].to_numpy(float))
            tm_rel["score"] = r_t + eps_rel * np.random.default_rng(a.seed + 6000).random(len(r_t))
        if a.xai:
            write_xai(a, det, prep, tm, Xt, thr, od, st if a.det == "lstm" else None, base=xai_base)
        rep["test_n"] = int(keep_t.sum())
        rep["t_test_s"] = round(time.time() - t3, 1)
        rep["peak_rss_mb_total"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    cfg = dict(vars(a), budgets=BUDGETS, refractory=REFRACTORY, train_cap=TRAIN_CAP, prep=dict(top_k=prep.top_k, nan_max=prep.nan_max, clip=prep.clip))
    if a.mode == "full" and a.last_step:  # K65 V23: kardeş koşu dizini <run_id>__last
        vid = f"{run_id}__last"
        vd = ROOT / "results/runs" / vid
        vd.mkdir(parents=True, exist_ok=True)
        mv_last.drop(columns=[c for c in ("split",) if c in mv_last]).to_parquet(vd / "scores_val.parquet", index=False)
        tm_last.loc[keep_t].drop(columns=["split"]).to_parquet(vd / "scores_test.parquet", index=False)
        (vd / "config.json").write_text(json.dumps(dict(cfg, scoring="last_step", parent_run=run_id), indent=1))
        (vd / "report.json").write_text(json.dumps(dict(rep, run_id=vid, parent_run=run_id, scoring="last_step", thresholds=thr_last,
                                                        val_events_per_hour=ev_last, tie_eps=eps_last, test_n=int(keep_t.sum()),
                                                        val_score_q=dict(zip(["p50", "p99", "p999"], [float(np.quantile(mv_last["score"], q)) for q in (0.5, 0.99, 0.999)]))),
                                                   indent=1, ensure_ascii=False))
        print(f"son pencere skoru: {len(tm_last)} test örneği -> {vd}", file=sys.stderr, flush=True)
    if a.mode == "full" and hrel is not None:  # K69 B11: kardeş koşu dizini <run_id>__hrel
        vid = f"{run_id}__hrel"
        vd = ROOT / "results/runs" / vid
        vd.mkdir(parents=True, exist_ok=True)
        mv_rel.drop(columns=[c for c in ("split",) if c in mv_rel]).to_parquet(vd / "scores_val.parquet", index=False)
        tm_rel.loc[keep_t].drop(columns=["split"]).to_parquet(vd / "scores_test.parquet", index=False)
        hsum = {k: v for k, v in hrel.items() if k not in ("med", "mad")}
        (vd / "config.json").write_text(json.dumps(dict(cfg, scoring="host_relative", parent_run=run_id), indent=1))
        (vd / "report.json").write_text(json.dumps(dict(rep, run_id=vid, parent_run=run_id, scoring="host_relative", host_rel=hsum,
                                                        thresholds=thr_rel, val_events_per_hour=ev_rel, tie_eps=eps_rel,
                                                        test_n=int(keep_t.sum()),
                                                        val_score_q=dict(zip(["p50", "p99", "p999"], [float(np.quantile(mv_rel["score"], q)) for q in (0.5, 0.99, 0.999)]))),
                                                   indent=1, ensure_ascii=False))
        print(f"host-göreli skor: taban {hsum} -> {vd}", file=sys.stderr, flush=True)
    if a.mode == "full" and a.test_variants:  # K65 B6: aynı model, ek test kökleri -> kardeş koşu dizinleri
        del Xt
        for spec in [x for x in a.test_variants.split(",") if x]:
            name, root = spec.split("=", 1)
            tv = time.time()
            vm, _, _ = score_test(test, root)
            vid = f"{run_id}__{name}"
            vd = ROOT / "results/runs" / vid
            vd.mkdir(parents=True, exist_ok=True)
            vm.drop(columns=["split"]).to_parquet(vd / "scores_test.parquet", index=False)
            (vd / "config.json").write_text(json.dumps(dict(cfg, test_variant=name, test_root=root, parent_run=run_id), indent=1))
            (vd / "report.json").write_text(json.dumps(dict(rep, run_id=vid, parent_run=run_id, test_variant=name, test_root=root,
                                                            test_n=int(len(vm)), t_test_s=round(time.time() - tv, 1)),
                                                       indent=1, ensure_ascii=False))
            print(f"varyant {name}: {len(vm)} test örneği -> {vd}", file=sys.stderr, flush=True)
    (od / "config.json").write_text(json.dumps(cfg, indent=1))
    (od / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps({k: rep[k] for k in ("run_id", "train_n", "val_n", "d_features", "val_hours", "val_events_per_hour",
                                           "t_fit_s", "t_score_val_s", "peak_rss_mb", "epochs_run")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
