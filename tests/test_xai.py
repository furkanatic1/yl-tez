"""AS5 (K57): açıklama fonksiyonları aykırı özniteliği öne çıkarmalı."""
import numpy as np

from yltez.detectors import make


def test_explain_highlights_anomalous_feature():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 6))
    Xt = X[:3].copy()
    Xt[0, 3] = 8.0
    Xt[1, [1, 4]] = 6.0
    for name in ("if", "ecod", "maxz"):
        e = make(name, 11).fit(X).explain(Xt)
        assert e.shape == Xt.shape and np.isfinite(e).all()
        assert int(np.argmax(e[0])) == 3, name
        assert set(np.argsort(-e[1])[:2]) == {1, 4}, name
