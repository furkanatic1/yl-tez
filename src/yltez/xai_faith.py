"""AS5 açıklama sadakati (faithfulness; K61): silme (deletion) testi.

Bir açıklama, skorun gerçekten dayandığı öznitelikleri gösteriyorsa, en katkılı k öznitelik "normal" bir değere
(eğitim medyanı, dönüştürülmüş uzayda) çekildiğinde anomali skoru, rastgele seçilen k öznitelik çekildiğinden
daha fazla düşmeli. Dedektörden bağımsız: yalnız score_fn ve açıklama matrisi gerekir. LSTM sekanslarında
öznitelik bütün zaman adımlarında değiştirilir (açıklama da zaman ortalaması).
Çıktı (örnek başına): s0, top{k} (en katkılı k silindikten sonra skor), rnd{k} (rastgele k, n_rand ortalaması),
rndflip{k} (rastgele k sonrası skorun eşiğin altına düştüğü çekiliş oranı).
"""
from __future__ import annotations

import numpy as np


def _set(X, cols, base):
    n = X.shape[0]
    ar = np.arange(n)
    for c in range(cols.shape[1]):
        j = cols[:, c]
        if X.ndim == 2:
            X[ar, j] = base[j]
        else:
            X[ar, :, j] = base[j][:, None]
    return X


def deletion_test(score_fn, X, E, base, thr=None, ks=(1, 3, 5), n_rand=5, seed=0):
    X = np.asarray(X, dtype=np.float32)
    E = np.nan_to_num(np.asarray(E, dtype=float), nan=-np.inf)
    base = np.nan_to_num(np.asarray(base, dtype=np.float32))
    n, d = E.shape
    order = np.argsort(-E, axis=1, kind="stable")
    rng = np.random.default_rng(seed)
    out = {"s0": np.asarray(score_fn(X), float)}
    for k in ks:
        k = min(k, d)
        out[f"top{k}"] = np.asarray(score_fn(_set(X.copy(), order[:, :k], base)), float)
        R = np.stack([np.asarray(score_fn(_set(X.copy(), np.argsort(rng.random((n, d)), axis=1)[:, :k], base)), float)
                      for _ in range(n_rand)])
        out[f"rnd{k}"] = R.mean(0)
        if thr is not None:
            out[f"rndflip{k}"] = (R < thr).mean(0)
    return out
