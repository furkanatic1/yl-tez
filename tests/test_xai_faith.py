"""K61: silme testi — sadık açıklama rastgeleden fazla skor düşürmeli; ters açıklama düşürmemeli."""
import numpy as np

from yltez.detectors import make
from yltez.xai_faith import deletion_test


def _data():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(3000, 30)).astype(np.float32)
    Xt = rng.normal(size=(200, 30)).astype(np.float32)
    for i in range(200):  # her test örneğinde 2 aykırı öznitelik
        Xt[i, rng.choice(30, 2, replace=False)] += 7.0
    return X, Xt, np.median(X, axis=0)


def test_deletion_faithful_vs_reversed():
    X, Xt, base = _data()
    for name in ("if", "ecod", "maxz"):
        det = make(name, 11).fit(X)
        E = det.explain(Xt)
        thr = float(np.quantile(det.score(X), 0.99))
        F = deletion_test(det.score, Xt, E, base, thr=thr, ks=(1, 3), n_rand=5)
        assert set(F) == {"s0", "top1", "rnd1", "rndflip1", "top3", "rnd3", "rndflip3"}
        assert np.allclose(F["s0"], det.score(Xt))
        win = (F["top3"] < F["rnd3"]).mean()
        assert win > 0.9, (name, win)
        assert (F["top3"] < thr).mean() >= F["rndflip3"].mean(), name
        R = deletion_test(det.score, Xt, -E, base, ks=(3,), n_rand=5)  # ters sıralama: en az katkılılar silinir
        assert (R["top3"] < R["rnd3"]).mean() < 0.5, name


def test_deletion_sequences_shape():
    rng = np.random.default_rng(0)
    S = rng.normal(size=(20, 4, 6)).astype(np.float32)
    S[:, :, 2] += 5.0
    E = np.zeros((20, 6))
    E[:, 2] = 1.0
    score = lambda Z: np.abs(Z).mean(axis=(1, 2))  # noqa: E731 — sekans skoru vekili
    F = deletion_test(score, S, E, np.zeros(6), ks=(1,), n_rand=3)
    assert (F["top1"] < F["s0"]).all() and (F["top1"] <= F["rnd1"]).all()


def test_deletion_torch_models():
    """AE / LSTM-AE (torch yalnız VM'de): silme testi çalışır, AE açıklaması rastgeleden iyi."""
    import pytest
    pytest.importorskip("torch")
    X, Xt, base = _data()
    det = make("ae", 11, epochs=5, patience=2).fit(X[:2500], X[2500:])
    F = deletion_test(det.score, Xt, det.explain(Xt), base, ks=(3,), n_rand=3)
    assert np.isfinite(F["top3"]).all() and (F["top3"] < F["rnd3"]).mean() > 0.6
    rng = np.random.default_rng(2)
    S = rng.normal(size=(600, 5, 8)).astype(np.float32)
    St = rng.normal(size=(40, 5, 8)).astype(np.float32)
    St[:, :, 3] += 6.0
    lstm = make("lstm", 11, epochs=3, patience=2).fit(S[:500], S[500:])
    E = lstm.explain(St)
    assert E.shape == (40, 8)
    G = deletion_test(lstm.score, St, E, np.zeros(8, np.float32), ks=(1,), n_rand=3)
    assert np.isfinite(G["top1"]).all() and (G["top1"] < G["rnd1"]).mean() > 0.5
