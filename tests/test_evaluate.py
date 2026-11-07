"""Değerlendirici birim testleri (ANALYSIS_PLAN §11.2): yapay epizodlar ve bilinen alarm anları."""
import numpy as np
import pandas as pd
import pytest

from yltez.evaluate import (alarm_events, alarm_hits, calibrate_threshold, classify_events, detection_rate_within, km_curve,
                            rmst, ttd_table)


def inst(rows):
    return pd.DataFrame(rows, columns=["t", "h1", "h2", "score", "cls"])


def test_refractory_merges_same_host_and_counts_both_endpoints():
    x = inst([(0, "A", None, 9, "benign"), (100, "A", None, 9, "benign"), (400, "A", None, 9, "benign"),
              (50, "B", "C", 9, "benign")])
    ev = alarm_events(x, thr=5, refractory=300)
    assert sorted(zip(ev["host"], ev["t"])) == [("A", 0), ("A", 400), ("B", 50), ("C", 50)]


def test_threshold_respects_budget():
    rng = np.random.default_rng(0)
    n = 2000
    x = inst([(i * 3.6, f"h{i % 50}", None, s, "benign") for i, s in enumerate(rng.normal(size=n))])
    hours = n * 3.6 / 3600
    thr = calibrate_threshold(x, budget=5, hours=hours)
    assert len(alarm_events(x, thr)) / hours <= 5
    # bir alt skora inilirse bütçe aşılmalı (en küçük uygun eşik)
    lower = np.max(x["score"][x["score"] < thr])
    assert len(alarm_events(x, lower)) / hours > 5


def test_ttd_subject_counterpart_window_and_censoring():
    eps = pd.DataFrame([dict(ep_id=1, t0=1000, t_end=2000, hosts={"S", "T"}),
                        dict(ep_id=2, t0=5000, t_end=5600, hosts={"U"})])
    ev = pd.DataFrame([dict(host="X", t=1100, idx=0, cls="benign"),   # başka host: sayılmaz
                       dict(host="T", t=1300, idx=1, cls="benign"),   # karşı taraf: tespit (K34)
                       dict(host="S", t=900, idx=2, cls="benign"),    # epizod öncesi: sayılmaz
                       dict(host="U", t=5700, idx=3, cls="attack")])  # epizod sonrası: sansür
    tt = ttd_table(eps, ev).set_index("ep_id")
    assert tt.loc[1, "detected"] and tt.loc[1, "ttd"] == 300
    assert (not tt.loc[2, "detected"]) and tt.loc[2, "ttd"] == 600


def test_event_classes_ignore_true_false():
    eps = pd.DataFrame([dict(ep_id=1, t0=0, t_end=100, hosts={"S"})])
    ev = pd.DataFrame([dict(host="S", t=50, idx=0, cls="benign"), dict(host="Z", t=50, idx=1, cls="background"),
                       dict(host="Z", t=500, idx=2, cls="benign"), dict(host="Y", t=500, idx=3, cls="attack")])
    assert list(classify_events(ev, eps)) == ["true", "ignore", "false", "true"]


def test_km_and_rmst_known_values():
    ttd = np.array([10.0, 20.0, 30.0, 40.0])
    det = np.array([True, True, False, True])
    t, s = km_curve(ttd, det)
    assert np.allclose(s, [1.0, 0.75, 0.5, 0.0])
    # alan: 0-10:1, 10-20:0.75, 20-40:0.5, 40-60:0 -> 10 + 7.5 + 10 = 27.5
    assert rmst(ttd, det, tau=60) == pytest.approx(27.5)
    assert detection_rate_within(ttd, det, 20) == 0.5


def test_ttd_monotone_in_budget_despite_refractory():
    """Saldırı öncesi zararsız alarm, bekleme süresiyle saldırının ilk alarmını yutmamalı (TTD eşik aşımından)."""
    eps = pd.DataFrame([dict(ep_id=1, t0=1000, t_end=3000, hosts={"S"})])
    x = inst([(900, "S", None, 3, "benign"),    # sadece düşük eşikte alarm (saldırı öncesi)
              (1060, "S", None, 6, "attack")])  # iki eşikte de alarm
    hi = ttd_table(eps, alarm_hits(x, thr=5)).iloc[0]
    lo = ttd_table(eps, alarm_hits(x, thr=2)).iloc[0]
    assert hi["ttd"] == 60 and lo["ttd"] == 60
    # olay tabanlı hesap bu durumda saldırıyı yutardı (bekleme süresi 300 sn):
    assert ttd_table(eps, alarm_events(x, 2, 300)).iloc[0]["detected"] == False  # noqa: E712
