"""Dedektörler (ANALYSIS_PLAN §6). Hiperparametreler sabit; testte ayar yok."""
from __future__ import annotations

import sys
import time

import numpy as np


def _log(msg):
    print(msg, file=sys.stderr, flush=True)


class IFDetector:
    name = "if"

    def __init__(self, seed: int, n_jobs: int = 4):
        from sklearn.ensemble import IsolationForest
        self.m = IsolationForest(n_estimators=300, max_samples=256, max_features=1.0, random_state=seed, n_jobs=n_jobs)

    def fit(self, X, Xval=None):
        self.m.fit(X)
        return self

    def score(self, X):
        return -self.m.score_samples(X)


class ECODDetector:
    """ECOD (Li vd., 2023) — endüktif uygulama: ampirik CDF'ler SADECE eğitim verisinden.
    (PyOD'un decision_function'ı ECDF'i eğitim + yeni veri birleşiminden hesaplar; test dağılımına bağımlılığı önlemek için
    burada eğitim ECDF'i kullanılır. Bkz. ANALYSIS_PLAN §12.)"""
    name = "ecod"

    def __init__(self, seed: int | None = None):
        pass

    def fit(self, X, Xval=None):
        X = np.asarray(X, dtype=np.float64)
        self.sorted_ = np.sort(X, axis=0)
        self.n_ = X.shape[0]
        m = X.mean(0)
        s = X.std(0)
        s[s == 0] = 1.0
        self.skew_ = ((X - m) ** 3).mean(0) / s ** 3
        return self

    def score(self, X):
        X = np.asarray(X, dtype=np.float64)
        n = self.n_
        left = np.empty_like(X)
        right = np.empty_like(X)
        for j in range(X.shape[1]):
            col = self.sorted_[:, j]
            left[:, j] = (np.searchsorted(col, X[:, j], side="right") + 1) / (n + 1)     # P(X <= x)
            right[:, j] = (n - np.searchsorted(col, X[:, j], side="left") + 1) / (n + 1)  # P(X >= x)
        ol, orr = -np.log(left), -np.log(right)
        auto = np.where(self.skew_ < 0, ol, orr)
        return np.maximum.reduce([ol.sum(1), orr.sum(1), auto.sum(1)])


class MaxZDetector:
    """Referans taban çizgisi (K49): ön işlenmiş (medyan/IQR ölçekli, ±10 kırpılmış) öznitelik vektöründe max |z|;
    kırpma sınırındaki eşitlikler için 1e-3 x ortalama |z| eklenir. Eğitim gerekmez (ölçek Prep'te eğitimden)."""
    name = "maxz"

    def __init__(self, seed: int | None = None):
        pass

    def fit(self, X, Xval=None):
        return self

    def score(self, X):
        A = np.abs(np.asarray(X, dtype=np.float64))
        return A.max(1) + 1e-3 * A.mean(1)


def _torch_setup(seed: int, threads: int = 4):
    import torch
    # K51: MKL VML dağıtıcısını TEK iş parçacığında başlat (çok iş parçacıklı ilk sqrt çağrısında AVX çekirdeği
    # seçilip SIGILL alınıyordu; çökmeler hep eğitimin ilk adımında). RNG'ye dokunmaz.
    torch.set_num_threads(1)
    torch.full((4096,), 2.0).sqrt()
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(threads)
    return torch


class DenseAE:
    name = "ae"

    def __init__(self, seed: int, epochs: int = 50, patience: int = 5, batch: int = 512, lr: float = 1e-3, wd: float = 1e-5,
                 min_steps: int = 5000, max_epochs: int = 500, patience_steps: int = 500):
        self.seed, self.epochs, self.patience, self.batch, self.lr, self.wd = seed, epochs, patience, batch, lr, wd
        self.min_steps, self.max_epochs_cap, self.patience_steps = min_steps, max_epochs, patience_steps

    def _budget(self, n):
        """K50: eğitim bütçesi gradyan adımıyla. Epoch üst sınırı = max(epochs, ceil(min_steps / adım_per_epoch)) (<= cap);
        sabır = max(patience, ceil(patience_steps / adım_per_epoch)). Büyük veride (>= ~51 bin örnek) 50 / 5 aynen kalır."""
        nb = max(1, -(-n // self.batch))
        self.max_epochs = int(min(self.max_epochs_cap, max(self.epochs, -(-self.min_steps // nb))))
        self.patience_eff = int(max(self.patience, -(-self.patience_steps // nb)))
        return self.max_epochs, self.patience_eff

    def _net(self, d):
        nn = self.torch.nn
        return nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 8), nn.ReLU(),
                             nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, d))

    def fit(self, X, Xval):
        torch = self.torch = _torch_setup(self.seed)
        X = torch.as_tensor(np.asarray(X, dtype=np.float32))
        V = torch.as_tensor(np.asarray(Xval, dtype=np.float32))
        self.net = self._net(X.shape[1])
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        g = torch.Generator().manual_seed(self.seed)
        best, bad, self.history = np.inf, 0, []
        max_ep, pat = self._budget(len(X))
        for ep in range(max_ep):
            self.net.train()
            perm = torch.randperm(len(X), generator=g)
            for i in range(0, len(X), self.batch):
                b = X[perm[i:i + self.batch]]
                opt.zero_grad()
                loss = ((self.net(b) - b) ** 2).mean()
                loss.backward()
                opt.step()
            v = float(self.score(V).mean())
            self.history.append(v)
            _log(f"[{self.name}] epoch {ep + 1}/{max_ep} val_loss={v:.6f} ({time.strftime('%H:%M:%S')})")
            if v < best - 1e-6:
                best, bad = v, 0
                self.best_state = {k: t.clone() for k, t in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= pat:
                    break
        if not hasattr(self, "best_state"):
            raise RuntimeError(f"doğrulama kaybı hiç iyileşmedi / NaN: ilk değerler {self.history[:3]}")
        self.net.load_state_dict(self.best_state)
        self.epochs_run = len(self.history)
        return self

    def score(self, X):
        torch = self.torch
        self.net.eval()
        X = torch.as_tensor(np.asarray(X, dtype=np.float32))
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 65536):
                b = X[i:i + 65536]
                out.append(((self.net(b) - b) ** 2).mean(1).numpy())
        return np.concatenate(out) if out else np.array([])


class LSTMAE(DenseAE):
    """Girdi: (N, L, d) sekanslar. Skor: sekansın ortalama yeniden yapılandırma hatası."""
    name = "lstm"

    def _net(self, d):
        torch = self.torch
        nn = torch.nn

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.enc = nn.LSTM(d, 64, batch_first=True)
                self.dec = nn.LSTM(64, 64, batch_first=True)
                self.out = nn.Linear(64, d)

            def forward(self, x):
                _, (h, _) = self.enc(x)
                z = h[-1].unsqueeze(1).repeat(1, x.shape[1], 1)
                y, _ = self.dec(z)
                return self.out(y)
        return Net()

    def fit(self, X, Xval):
        torch = self.torch = _torch_setup(self.seed)
        X = torch.as_tensor(np.asarray(X, dtype=np.float32))
        V = torch.as_tensor(np.asarray(Xval, dtype=np.float32))
        self.net = self._net(X.shape[2])
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        g = torch.Generator().manual_seed(self.seed)
        best, bad, self.history = np.inf, 0, []
        max_ep, pat = self._budget(len(X))
        for ep in range(max_ep):
            self.net.train()
            perm = torch.randperm(len(X), generator=g)
            for i in range(0, len(X), self.batch):
                b = X[perm[i:i + self.batch]]
                opt.zero_grad()
                loss = ((self.net(b) - b) ** 2).mean()
                loss.backward()
                opt.step()
            v = float(self.score(V).mean())
            self.history.append(v)
            _log(f"[{self.name}] epoch {ep + 1}/{max_ep} val_loss={v:.6f} ({time.strftime('%H:%M:%S')})")
            if v < best - 1e-6:
                best, bad = v, 0
                self.best_state = {k: t.clone() for k, t in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= pat:
                    break
        if not hasattr(self, "best_state"):
            raise RuntimeError(f"doğrulama kaybı hiç iyileşmedi / NaN: ilk değerler {self.history[:3]}")
        self.net.load_state_dict(self.best_state)
        self.epochs_run = len(self.history)
        return self

    def score(self, X):
        torch = self.torch
        self.net.eval()
        X = torch.as_tensor(np.asarray(X, dtype=np.float32))
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 8192):
                b = X[i:i + 8192]
                out.append(((self.net(b) - b) ** 2).mean((1, 2)).numpy())
        return np.concatenate(out) if out else np.array([])


def make(name: str, seed: int, epochs: int = 50, patience: int = 5):
    cls = {"if": IFDetector, "ecod": ECODDetector, "ae": DenseAE, "lstm": LSTMAE, "maxz": MaxZDetector}[name]
    if name in ("ae", "lstm"):
        return cls(seed, epochs=epochs, patience=patience)
    return cls(seed)
