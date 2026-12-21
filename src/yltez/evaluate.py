"""Değerlendirme çekirdeği (ANALYSIS_PLAN §7–§8): eşik ayarı, alarm olayları, TTD, yanlış alarm/saat, tespit eğrisi, RMST.

Örnek tablosu (instances) sütunları:
  t      : alarm anı (akış dışa verme / ara kayıt anı / pencere sonu), epoch sn
  h1, h2 : örneğin ait olduğu iç host(lar) (pencere: h1 = host, h2 = None; akış: iç uçlar)
  score  : aykırılık skoru (büyük = daha aykırı)
  cls    : benign | attack | attempted | background | unmatched | uncertain
  day    : (isteğe bağlı) gün; şans kontrolünde gün içi kaydırma için
Epizod tablosu: ep_id, t0, t_end, hosts (özne + iç karşı taraflar; küme),
  contacts (isteğe bağlı): {host: (ilk, son)} — host'un epizoddaki saldırı temas aralığı (özne için epizodun kendisi).
Doğru alarm alanı (K45, K46): özne [t0, t_end + G]; karşı taraf [max(t0, ilk temas), son temas + G]; G = dışa verme
  gecikmesi + pencere kovası payı. "wide" kipinde bütün host'lar [t0, t_end + G] (duyarlılık).
Tespit edilmeyen epizod: ttd = inf (epizod bütünüyle gözlendiği için sansür yok; bitiş = tespit fırsatının sonu, K45).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

IGNORE = {"attempted", "background", "unmatched", "uncertain"}
GRACE = 360.0  # sn: en uzun dışa verme gecikmesi (Zeek kapanmamış TCP 300 / NFStream active 300) + pencere kovası 60


def _expand_hosts(inst: pd.DataFrame) -> pd.DataFrame:
    extra = ["day"] if "day" in inst.columns else []
    a = inst[["t", "h1", "cls"] + extra].rename(columns={"h1": "host"}).assign(idx=inst.index)
    b = inst.loc[inst["h2"].notna(), ["t", "h2", "cls"] + extra].rename(columns={"h2": "host"}).assign(
        idx=inst.index[inst["h2"].notna()])
    x = pd.concat([a, b], ignore_index=True)
    return x[x["host"].notna()]


def _empty(inst: pd.DataFrame) -> pd.DataFrame:
    """Eşiği aşan örnek yoksa: _expand_hosts ile aynı sütunlar (gün dahil) — boş sonuçlar sonraki adımları bozmasın."""
    return pd.DataFrame(columns=["host", "t", "idx", "cls"] + (["day"] if "day" in inst.columns else []))


def alarm_events(inst: pd.DataFrame, thr: float, refractory: float = 300.0) -> pd.DataFrame:
    """Eşiği aşan örneklerden host başına bekleme süreli alarm olayları (açgözlü: olaydan sonra `refractory` sn sessiz)."""
    hit = inst[inst["score"] >= thr]
    if hit.empty:
        return _empty(inst)
    x = _expand_hosts(hit).sort_values(["host", "t"], kind="mergesort")
    keep = np.zeros(len(x), dtype=bool)
    hosts, ts = x["host"].to_numpy(), x["t"].to_numpy()
    last_h, last_t = None, -np.inf
    for i in range(len(x)):
        if hosts[i] != last_h:
            last_h, last_t = hosts[i], -np.inf
        if ts[i] - last_t >= refractory:
            keep[i] = True
            last_t = ts[i]
    return x[keep].reset_index(drop=True)


def val_hours(val: pd.DataFrame, context: str, W: float = 300.0, block: float = 1800.0, gap: float = 3600.0,
              min_span="auto") -> float:
    """Doğrulama gözlem süresi (saat) = doğrulama bloğu sayısı x blok başına gözlenen süre (K55).
    Bloklar (K40) 30 dk'dır ve aralarında >= 2 saat eğitim verisi vardır; bu yüzden gün içinde sıralı doğrulama anlarında
    `gap` (1 sa) üstü her boşluk yeni bloktur. Blok başına süre: akış = 30 dk; pencere = 30 dk - W (purge edilen kısım).
    K72 (varsayılan min_span="auto" = yarım blok): gözlenen süresi daha kısa bloklar sayılmaz (make_splits'te ızgara başlangıcından önceki birkaç
    kayıt -1 % 5 = 4 ile doğrulamaya düşüyor ve tam blok sayılıyordu). min_span=None eski (K55) davranışıdır.
    (Eski hesap, doğrulama örneklerinin değdiği epoch'a hizalı 30 dk'lık kutuları sayıyordu; blok ızgarası epoch'a hizalı
    olmadığından her blok çoğu zaman 2 kutu sayılıyor ve süre ~2 kat fazla çıkıyordu -> eşik ~2 x B'ye göre ayarlanıyordu.)"""
    if not len(val):
        return 0.0
    per_s = block - (W if context == "window" else 0.0)
    if isinstance(min_span, str):  # "auto" (K72, varsayılan): yarım bloktan kısa kırıntılar sayılmaz
        min_span = 0.5 * per_s
    n = 0
    days = val["day"] if "day" in val.columns else pd.Series(0, index=val.index)
    for _, t in val.groupby(days.to_numpy())["t"]:
        u = np.unique(t.to_numpy(float))
        if min_span is None:
            n += 1 + int((np.diff(u) > gap).sum())
        else:  # K72: bloklar tek tek; gözlenen süresi min_span'den kısa "blok" sayılmaz (ör. blok ızgarası öncesi kırıntı)
            cut = np.where(np.diff(u) > gap)[0] + 1
            n += sum(int(b[-1] - b[0] >= min_span) for b in np.split(u, cut))
    per = (block - (W if context == "window" else 0.0)) / 3600.0
    return float(n * per)


def validation_support(val: pd.DataFrame, context: str, W: float = 300.0, block: float = 1800.0, gap: float = 3600.0):
    """K73: kalibrasyonda kullanılacak doğrulama kayıtları VE süresi aynı destekten. Gözlenen süresi yarım bloktan kısa
    "bloklar" (blok ızgarası öncesi kırıntı, K72) hem süreden hem kayıtlardan çıkarılır.
    Döner: (val_cal, hours, diag) — diag: blok sayısı, çıkarılan blok ve kayıt sayısı."""
    if not len(val):
        return val, 0.0, dict(n_blocks=0, n_dropped_blocks=0, n_dropped_rows=0)
    per_s = block - (W if context == "window" else 0.0)
    days = val["day"] if "day" in val.columns else pd.Series(0, index=val.index)
    keep = np.ones(len(val), dtype=bool)
    n_blk = n_drop = 0
    t_all = val["t"].to_numpy(float)
    d_all = days.to_numpy()
    for d in pd.unique(d_all):
        idx = np.flatnonzero(d_all == d)
        o = idx[np.argsort(t_all[idx], kind="mergesort")]
        tt = t_all[o]
        cut = np.where(np.diff(tt) > gap)[0] + 1
        for seg in np.split(np.arange(len(o)), cut):
            n_blk += 1
            if tt[seg[-1]] - tt[seg[0]] < 0.5 * per_s:
                keep[o[seg]] = False
                n_drop += 1
    vc = val[keep]
    hours = val_hours(vc, context, W, block, gap, min_span=None)
    return vc, hours, dict(n_blocks=n_blk, n_dropped_blocks=n_drop, n_dropped_rows=int((~keep).sum()))


def val_blocks(val: pd.DataFrame, gap: float = 3600.0) -> list:
    """K72 tanı: (gün, başlangıç, bitiş, örnek sayısı) doğrulama blokları (val_hours ile aynı ayrım)."""
    out = []
    days = val["day"] if "day" in val.columns else pd.Series(0, index=val.index)
    for d, t in val.groupby(days.to_numpy())["t"]:
        u = np.sort(t.to_numpy(float))
        cut = np.where(np.diff(u) > gap)[0] + 1
        for b in np.split(u, cut):
            out.append((d, float(b[0]), float(b[-1]), int(len(b))))
    return out


def alarm_hits(inst: pd.DataFrame, thr: float) -> pd.DataFrame:
    """Eşiği aşan bütün örnekler (bekleme süresi YOK), host'lara açılmış: TTD bunlardan hesaplanır (§8.1)."""
    hit = inst[inst["score"] >= thr]
    if hit.empty:
        return _empty(inst)
    return _expand_hosts(hit).reset_index(drop=True)


def events_per_hour(inst: pd.DataFrame, thr: float, hours: float, refractory: float = 300.0) -> float:
    return len(alarm_events(inst, thr, refractory)) / hours


def calibrate_threshold(val: pd.DataFrame, budget: float, hours: float, refractory: float = 300.0) -> float:
    """Doğrulama benign örneklerinde saatlik alarm olayı <= budget olan en küçük eşik (skor değerleri üzerinde ikili arama)."""
    cand = np.unique(val["score"].to_numpy())
    lo, hi = 0, len(cand) - 1
    if events_per_hour(val, cand[hi], hours, refractory) > budget:
        return float(np.nextafter(cand[hi], np.inf))
    while lo < hi:
        mid = (lo + hi) // 2
        if events_per_hour(val, cand[mid], hours, refractory) <= budget:
            hi = mid
        else:
            lo = mid + 1
    return float(cand[lo])


def host_windows(episodes: pd.DataFrame, grace: float = GRACE, mode: str = "contact", tail: float = 0.0) -> pd.DataFrame:
    """Epizod başına doğru alarm alanı: (ep_id, host, lo, hi, t0). tail: alanın sonuna eklenen bağlam hafızası payı (K56;
    sadece yanlış alarm sınıflamasında kullanılır, TTD'de asla)."""
    rows = []
    use_contacts = mode == "contact" and "contacts" in episodes.columns
    for e in episodes.itertuples():
        if use_contacts:
            for h, (a, b) in e.contacts.items():
                rows.append((e.ep_id, h, max(float(a), e.t0), float(b) + grace + tail, e.t0))
        else:
            for h in e.hosts:
                rows.append((e.ep_id, h, e.t0, e.t_end + grace + tail, e.t0))
    return pd.DataFrame(rows, columns=["ep_id", "host", "lo", "hi", "t0"])


def _matches(events: pd.DataFrame, win: pd.DataFrame) -> pd.DataFrame:
    if events.empty or win.empty:
        return pd.DataFrame(columns=["ep_id", "t", "t0", "_row"])
    ev = events[["host", "t"]].assign(_row=np.arange(len(events)))
    m = ev.merge(win, on="host")
    return m[(m["t"] >= m["lo"]) & (m["t"] <= m["hi"])]


def ttd_table(episodes: pd.DataFrame, hits: pd.DataFrame, grace: float = GRACE, mode: str = "contact") -> pd.DataFrame:
    """Epizod başına ilk doğru alarm anı - t0. Tespit yoksa detected=False, ttd=inf. span = t_end + G - t0 (fırsat süresi)."""
    win = host_windows(episodes, grace, mode)
    first = _matches(hits, win).groupby("ep_id")["t"].min()
    out = episodes[["ep_id", "t0", "t_end"]].copy()
    ft = out["ep_id"].map(first)
    out["detected"] = ft.notna().to_numpy()
    out["ttd"] = (ft - out["t0"]).fillna(np.inf).to_numpy(dtype=float)
    out["span"] = (out["t_end"] + grace - out["t0"]).to_numpy(dtype=float)
    return out[["ep_id", "detected", "ttd", "span"]].reset_index(drop=True)


def classify_events(events: pd.DataFrame, episodes: pd.DataFrame, grace: float = GRACE, mode: str = "contact",
                    tail: float = 0.0) -> pd.Series:
    """true (saldırı örneği ya da doğru alarm alanında) | ignore (ignore sınıfı örnek) | false."""
    out = np.full(len(events), "false", dtype=object)
    out[events["cls"].isin(IGNORE).to_numpy()] = "ignore"
    out[(events["cls"] == "attack").to_numpy()] = "true"
    m = _matches(events.reset_index(drop=True), host_windows(episodes, grace, mode, tail))
    out[m["_row"].to_numpy(dtype=int)] = "true"
    return pd.Series(out, index=events.index)


def detection_curve(ttd: np.ndarray, detected: np.ndarray, times: np.ndarray) -> np.ndarray:
    """F(t) = t anına kadar tespit edilen epizod oranı (tespit edilmeyenler hiçbir t'de sayılmaz)."""
    ttd = np.where(detected, ttd, np.inf)
    return np.array([float(np.mean(ttd <= t)) for t in times])


def rmst(ttd: np.ndarray, detected: np.ndarray, tau: float) -> float:
    """Kısıtlı ortalama tespit süresi = ortalama min(TTD, tau); tespit edilmeyen epizod tau sayılır (küçük = iyi).
    = integral_0^tau (1 - F(t)) dt (K45; KM yerine)."""
    t = np.where(detected, np.minimum(ttd, tau), tau)
    return float(np.mean(t)) if len(t) else float("nan")


def detection_rate_within(ttd: np.ndarray, detected: np.ndarray, horizon: float) -> float:
    return float(np.mean(detected & (ttd <= horizon)))


def chance_detection(hits: pd.DataFrame, episodes: pd.DataFrame, day_bounds: dict, horizons=(900, 3600), n: int = 200,
                     seed: int = 0, grace: float = GRACE, mode: str = "contact") -> dict:
    """Şans kontrolü (K49): alarm anları her gün içinde rastgele dairesel kaydırılır (host'lar ve zaman kümelenmesi korunur);
    tespit oranı ve ufuk içi tespit oranının kaydırılmış dağılımı. hits'te 'day' sütunu gerekir."""
    if hits.empty:  # eşiği aşan hiç örnek yok -> hiçbir kaydırmada tespit yok
        z = dict(mean=0.0, p95=0.0)
        return dict(n=n, det_rate=dict(z), within={str(k): dict(z) for k in horizons})
    h = hits[["day", "host", "t"]].drop_duplicates()
    rng = np.random.default_rng(seed)
    det, within = [], {k: [] for k in horizons}
    for _ in range(n):
        parts = []
        for d, g in h.groupby("day"):
            lo, hi = day_bounds[d]
            L = hi - lo
            if L <= 0:
                continue
            off = rng.uniform(0, L)
            parts.append(g.assign(t=lo + np.mod(g["t"].to_numpy() - lo + off, L)))
        sh = pd.concat(parts, ignore_index=True) if parts else h.iloc[:0]
        tt = ttd_table(episodes, sh, grace, mode)
        dd, tv = tt["detected"].to_numpy(bool), tt["ttd"].to_numpy()
        det.append(dd.mean() if len(dd) else np.nan)
        for k in horizons:
            within[k].append(detection_rate_within(tv, dd, k))
    q = lambda v: dict(mean=float(np.nanmean(v)), p95=float(np.nanquantile(v, 0.95)))  # noqa: E731
    return dict(n=n, det_rate=q(det), within={str(k): q(v) for k, v in within.items()})
