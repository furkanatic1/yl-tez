"""Değerlendirici birim testleri (ANALYSIS_PLAN §11.2): yapay epizodlar ve bilinen alarm anları."""
import numpy as np
import pandas as pd
import pytest

from yltez.evaluate import (GRACE, alarm_events, alarm_hits, calibrate_threshold, chance_detection, classify_events,
                            detection_curve, detection_rate_within, rmst, ttd_table)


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
                       dict(host="U", t=5600 + GRACE + 1, idx=3, cls="attack")])  # epizod + G sonrası: tespit değil
    tt = ttd_table(eps, ev).set_index("ep_id")
    assert tt.loc[1, "detected"] and tt.loc[1, "ttd"] == 300
    assert (not tt.loc[2, "detected"]) and np.isinf(tt.loc[2, "ttd"]) and tt.loc[2, "span"] == 600 + GRACE


def test_grace_counts_alarm_after_episode_end():
    """K45: son saldırı akışı epizod bitişinden sonra dışa verilir; G içindeki alarm tespittir."""
    eps = pd.DataFrame([dict(ep_id=1, t0=5000, t_end=5600, hosts={"U"})])
    ev = pd.DataFrame([dict(host="U", t=5600 + 120, idx=0, cls="benign")])  # NFStream idle 120 sn sonra
    tt = ttd_table(eps, ev).iloc[0]
    assert tt["detected"] and tt["ttd"] == 720
    assert list(classify_events(ev, eps)) == ["true"]


def test_counterpart_contact_window():
    """K46: karşı taraf host'un alarmı sadece kendi temas aralığında (+G) doğru; 'wide' kipinde bütün epizod."""
    eps = pd.DataFrame([dict(ep_id=1, t0=0, t_end=5000, hosts={"S", "T"}, contacts={"S": (0, 5000), "T": (3000, 3100)})])
    early = pd.DataFrame([dict(host="T", t=100, idx=0, cls="benign")])        # T henüz taranmadı
    late = pd.DataFrame([dict(host="T", t=3100 + GRACE, idx=0, cls="benign")])  # temas sonu + G
    assert not ttd_table(eps, early).iloc[0]["detected"]
    assert ttd_table(eps, early, mode="wide").iloc[0]["detected"]
    assert list(classify_events(early, eps)) == ["false"]
    assert ttd_table(eps, late).iloc[0]["ttd"] == 3100 + GRACE


def test_event_classes_ignore_true_false():
    eps = pd.DataFrame([dict(ep_id=1, t0=0, t_end=100, hosts={"S"})])
    ev = pd.DataFrame([dict(host="S", t=50, idx=0, cls="benign"), dict(host="Z", t=50, idx=1, cls="background"),
                       dict(host="Z", t=500, idx=2, cls="benign"), dict(host="Y", t=500, idx=3, cls="attack")])
    assert list(classify_events(ev, eps)) == ["true", "ignore", "false", "true"]


def test_detection_curve_and_rmst_known_values():
    """K45: tespit edilmeyen epizod hiçbir t'de tespit sayılmaz; RMST = ortalama min(TTD, tau)."""
    ttd = np.array([10.0, 20.0, np.inf, 40.0])
    det = np.array([True, True, False, True])
    assert np.allclose(detection_curve(ttd, det, np.array([0, 10, 20, 40, 1e9])), [0, 0.25, 0.5, 0.75, 0.75])
    assert rmst(ttd, det, tau=60) == pytest.approx((10 + 20 + 60 + 40) / 4)
    assert rmst(ttd, det, tau=25) == pytest.approx((10 + 20 + 25 + 25) / 4)
    assert detection_rate_within(ttd, det, 20) == 0.5


def test_chance_detection_matches_window_fraction():
    """K49: tek alarm, 10.000 sn'lik günde dairesel kaydırılınca 1.000 sn'lik epizod alanına ~%10 olasılıkla düşer."""
    eps = pd.DataFrame([dict(ep_id=1, t0=1000, t_end=2000, hosts={"S"})])
    hits = pd.DataFrame([dict(day="d", host="S", t=7000.0)])
    r = chance_detection(hits, eps, {"d": (0.0, 10000.0)}, horizons=(3600,), n=4000, seed=1, grace=0.0)
    assert r["det_rate"]["mean"] == pytest.approx(0.10, abs=0.02)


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


def test_no_hits_keeps_day_and_chance_zero():
    """Eşik bütün test skorlarının üstündeyse (ör. B=1) boş sonuçlar hata vermemeli (F6 değerlendirmesinde bulundu)."""
    x = inst([(0, "A", None, 1, "benign"), (50, "B", None, 2, "benign")]).assign(day="d")
    eps = pd.DataFrame([dict(ep_id=1, t0=0, t_end=100, hosts={"A"})])
    h = alarm_hits(x, thr=10)
    assert "day" in h.columns and "day" in alarm_events(x, 10).columns
    assert not ttd_table(eps, h).iloc[0]["detected"]
    r = chance_detection(h, eps, {"d": (0.0, 100.0)}, horizons=(3600,), n=5)
    assert r["det_rate"]["mean"] == 0.0 and r["within"]["3600"]["mean"] == 0.0


def test_val_hours_counts_blocks_not_epoch_bins():
    """K55: blok ızgarası epoch'a hizalı değilken süre, değilen 30 dk kutularıyla değil blok sayısıyla hesaplanır."""
    from yltez.evaluate import val_hours
    lo = 1000.0  # 30 dk'lık epoch ızgarasına hizasız
    t = np.concatenate([np.arange(lo + 7200, lo + 9000, 10.0), np.arange(lo + 16200, lo + 18000, 10.0)])
    v = pd.DataFrame({"day": "d", "t": t})
    old = np.unique(np.floor(t / 1800.0)).size * 0.5
    assert old == 2.0                                  # eski hesap: 4 kutu = 2 saat (yanlış)
    assert val_hours(v, "flow") == pytest.approx(1.0)  # 2 blok x 30 dk
    w = v[(v["t"] - lo) % 1800 >= 300]                 # pencere: blok başındaki W = 300 sn purge
    assert val_hours(w, "window", 300) == pytest.approx(2 * 1500 / 3600)
    two_days = pd.concat([v, v.assign(day="e")])
    assert val_hours(two_days, "flow") == pytest.approx(2.0)


def test_tail_only_affects_false_alarm_classification():
    """K56: bağlam hafızası payı epizod sonrası alarmı 'true' yapar ama TTD'yi değiştirmez."""
    eps = pd.DataFrame([dict(ep_id=1, t0=0, t_end=1000, hosts={"S"})])
    ev = pd.DataFrame([dict(host="S", t=1000 + GRACE + 1800, idx=0, cls="benign")])
    assert list(classify_events(ev, eps)) == ["false"]
    assert list(classify_events(ev, eps, tail=3600)) == ["true"]
    assert not ttd_table(eps, ev).iloc[0]["detected"]


def test_test_hours_robust_to_outlier_timestamps():
    """K59: tek bir aykırı (bir gün önceki) zaman damgası test süresini şişirmemeli."""
    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
    from evaluate_runs import test_hours
    t = np.arange(100000.0, 100000.0 + 2 * 3600, 5.0)
    sc = pd.DataFrame({"day": "d", "t": np.r_[t, 100000.0 - 86400]})
    assert test_hours(sc) == pytest.approx(2.0 + 1 / 60, abs=0.02)


def test_val_hours_ignores_fragment_before_block_grid():
    """K72: a few records before the block grid start (blk = -1 -> -1 % 5 == 4 -> 'val') must not count as a block."""
    from yltez.evaluate import val_hours
    t0 = 36000.0
    frag = np.arange(t0 - 30, t0, 5.0)                          # 30 s fragment
    blocks = [np.arange(t0 + k * 9000 + 7200, t0 + k * 9000 + 9000, 5.0) for k in range(3)]  # 3 real 30-min blocks
    v = pd.DataFrame({"day": "d", "t": np.concatenate([frag] + blocks)})
    assert val_hours(v, "flow") == pytest.approx(1.5)
    assert val_hours(v, "flow", min_span=None) == pytest.approx(2.0)   # legacy K55 behaviour


def test_validation_support_excludes_fragment_records_from_calibration():
    """K73: fragment records are removed from BOTH the duration and the calibration set, so a high score in the
    fragment cannot consume the alarm budget."""
    from yltez.evaluate import validation_support
    t0 = 36000.0
    frag = pd.DataFrame({"day": "d", "t": np.arange(t0 - 30, t0, 5.0), "score": 100.0, "h1": "x", "h2": None, "cls": "benign"})
    blk = pd.DataFrame({"day": "d", "t": np.arange(t0 + 7200, t0 + 9000, 5.0), "score": 0.0, "h1": "y", "h2": None, "cls": "benign"})
    blk.loc[blk.index[[10, 200]], "score"] = [5.0, 4.0]
    v = pd.concat([frag, blk], ignore_index=True)
    vc, hours, diag = validation_support(v, "flow")
    assert hours == pytest.approx(0.5) and diag["n_dropped_blocks"] == 1 and diag["n_dropped_rows"] == len(frag)
    assert (vc["score"] < 100).all()
    th = calibrate_threshold(vc, budget=4.0, hours=hours)           # 2 events allowed in 0.5 h
    assert th <= 4.0 + 1e-9                                         # both block alarms fit; the fragment is not spent
