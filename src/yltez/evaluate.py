"""Değerlendirme çekirdeği (ANALYSIS_PLAN §7–§8): eşik ayarı, alarm olayları, TTD, FPR@bütçe, KM/RMST.

Örnek tablosu (instances) sütunları:
  t      : alarm anı (akış dışa verme / ara kayıt anı / pencere sonu), epoch sn
  h1, h2 : örneğin ait olduğu iç host(lar) (pencere: h1 = host, h2 = None; akış: iç uçlar)
  score  : aykırılık skoru (büyük = daha aykırı)
  cls    : benign | attack | attempted | background | unmatched | uncertain
Epizod tablosu: ep_id, t0, t_end, hosts (özne + iç karşı taraflar; küme)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

IGNORE = {"attempted", "background", "unmatched", "uncertain"}


def _expand_hosts(inst: pd.DataFrame) -> pd.DataFrame:
    a = inst[["t", "h1", "cls"]].rename(columns={"h1": "host"}).assign(idx=inst.index)
    b = inst.loc[inst["h2"].notna(), ["t", "h2", "cls"]].rename(columns={"h2": "host"}).assign(
        idx=inst.index[inst["h2"].notna()])
    x = pd.concat([a, b], ignore_index=True)
    return x[x["host"].notna()]


def alarm_events(inst: pd.DataFrame, thr: float, refractory: float = 300.0) -> pd.DataFrame:
    """Eşiği aşan örneklerden host başına bekleme süreli alarm olayları (açgözlü: olaydan sonra `refractory` sn sessiz)."""
    hit = inst[inst["score"] >= thr]
    if hit.empty:
        return pd.DataFrame(columns=["host", "t", "idx", "cls"])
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


def alarm_hits(inst: pd.DataFrame, thr: float) -> pd.DataFrame:
    """Eşiği aşan bütün örnekler (bekleme süresi YOK), host'lara açılmış: TTD bunlardan hesaplanır (§8.1)."""
    hit = inst[inst["score"] >= thr]
    if hit.empty:
        return pd.DataFrame(columns=["host", "t", "idx", "cls"])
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


def ttd_table(episodes: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Epizod başına ilk doğru alarm; yoksa sansürlü (süre = epizod uzunluğu)."""
    rows = []
    for e in episodes.itertuples():
        m = events[events["host"].isin(e.hosts) & (events["t"] >= e.t0) & (events["t"] <= e.t_end)]
        if len(m):
            rows.append(dict(ep_id=e.ep_id, detected=True, ttd=float(m["t"].min() - e.t0)))
        else:
            rows.append(dict(ep_id=e.ep_id, detected=False, ttd=float(e.t_end - e.t0)))
    return pd.DataFrame(rows)


def classify_events(events: pd.DataFrame, episodes: pd.DataFrame) -> pd.Series:
    """true (saldırı örneği ya da epizod içi alarm) | ignore (ignore sınıfı örnek) | false."""
    out = np.full(len(events), "false", dtype=object)
    out[events["cls"].isin(IGNORE).to_numpy()] = "ignore"
    out[(events["cls"] == "attack").to_numpy()] = "true"
    for e in episodes.itertuples():
        m = (events["host"].isin(e.hosts) & (events["t"] >= e.t0) & (events["t"] <= e.t_end)).to_numpy()
        out[m] = "true"
    return pd.Series(out, index=events.index)


def km_curve(ttd: np.ndarray, detected: np.ndarray):
    """Kaplan–Meier S(t) = P(tespit edilmemiş, t anında); olay = tespit. (zamanlar, S) döndürür."""
    order = np.argsort(ttd, kind="mergesort")
    t, d = ttd[order], detected[order]
    times, surv, s, n = [0.0], [1.0], 1.0, len(t)
    i = 0
    while i < len(t):
        j = i
        while j < len(t) and t[j] == t[i]:
            j += 1
        ev = int(d[i:j].sum())
        if ev:
            s *= 1 - ev / n
            times.append(float(t[i]))
            surv.append(s)
        n -= j - i
        i = j
    return np.array(times), np.array(surv)


def rmst(ttd: np.ndarray, detected: np.ndarray, tau: float) -> float:
    """KM eğrisinin [0, tau] altındaki alan = kısıtlı ortalama tespit süresi (küçük = iyi)."""
    times, surv = km_curve(ttd, detected)
    m = times < tau
    tk, sk = times[m], surv[m]
    edges = np.append(tk[1:], tau)
    return float(np.sum((edges - tk) * sk))


def detection_rate_within(ttd: np.ndarray, detected: np.ndarray, horizon: float) -> float:
    return float(np.mean(detected & (ttd <= horizon)))
