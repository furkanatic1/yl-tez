"""Duyarlılık 3 (nofix) ve 8 (noign) dışlama maskeleri — sentetik veri kökünde."""
import os
import pathlib
import sys

import numpy as np
import pandas as pd


def _mod(tmp):
    os.environ["YL_DATA"] = str(tmp)
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
    import importlib
    import evaluate_runs
    importlib.reload(evaluate_runs)  # ROOT ortam değişkeninden
    return evaluate_runs


def test_windows_touching(tmp_path):
    er = _mod(tmp_path)
    # host a: işaretli akış kovası 100 (t = 6000 sn); W = 300 -> m_end 6000..6240 (kova 100..104) etkilenir
    m = er.windows_touching(np.array(["a"] * 7 + ["b"]), np.array([5940, 6000, 6060, 6240, 6300, 6360, 5000, 6000]), 300.0,
                            np.array(["a"]), np.array([100]))
    assert m.tolist() == [False, True, True, True, False, False, False, False]


def test_drop_mask_window_and_flow(tmp_path):
    er = _mod(tmp_path)
    day, d = "Friday-02-03-2018", "cse-cic-ids2018"
    wdir = tmp_path / f"features/window/{d}/zeek"
    wdir.mkdir(parents=True)
    # dosyada sıra karışık; load_day (host, m_end) sıralar -> row bu sıraya göre
    w = pd.DataFrame({"m_host": ["b", "a", "a", "b"], "m_end": [6000, 6060, 6000, 6300], "m_flows": [10, 10, 4, 3],
                      "m_attack_n": [0, 0, 1, 0], "m_ignore_n": [2, 9, 4, 1]})
    w.to_parquet(wdir / f"{day}_W300.parquet")
    sc = pd.DataFrame({"day": day, "row": [0, 1, 2, 3], "t": 0.0})  # sıralı: (a,6000) (a,6060) (b,6000) (b,6300)
    cfg = dict(ds="cic2018", sensor="zeek", context="window", W=300)
    assert er.drop_mask(sc, cfg, "noign").tolist() == [False, True, False, False]  # saldırı penceresi dışlanmaz
    zdir = tmp_path / f"interim/zeek/cse-cic-ids2018/{day}/parquet"
    zdir.mkdir(parents=True)
    pd.DataFrame({"src_file": ["capA", "capB"], "fix_status": ["replaced", ""]}).to_parquet(zdir / "conn.parquet")
    fdir = tmp_path / f"features/flow/{d}/zeek"
    fdir.mkdir(parents=True)
    pd.DataFrame({"m_kind": "final", "m_keep": True, "m_cls": "benign", "m_t_export": [6000.0, 6000.0],
                  "m_a": ["b", "a"], "m_b": ["x", "y"], "m_src_file": ["capA", "capB"]}).to_parquet(fdir / f"{day}.parquet")
    assert er.drop_mask(sc, cfg, "nofix").tolist() == [False, False, True, False]  # (b,6300) kova 101–105
    scf = pd.DataFrame({"day": day, "row": [1, 0], "t": 0.0})
    assert er.drop_mask(scf, dict(cfg, context="flow"), "nofix").tolist() == [False, True]


def test_drop_mask_nosnap(tmp_path):
    er = _mod(tmp_path)
    day, d = "Thursday-WorkingHours", "cic-ids2017"
    fdir = tmp_path / f"features/flow/{d}/zeek"
    fdir.mkdir(parents=True)
    pd.DataFrame({"m_kind": ["final", "snapshot", "final"]}).to_parquet(fdir / f"{day}.parquet")
    sc = pd.DataFrame({"day": day, "row": [2, 1, 0], "t": 0.0})
    assert er.drop_mask(sc, dict(ds="cic2017", sensor="zeek", context="flow", W=300), "nosnap").tolist() == [False, True, False]
