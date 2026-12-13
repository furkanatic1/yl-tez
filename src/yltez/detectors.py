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

    def explain(self, X):
        """AS5 (K57): yerel DIFFI-benzeri öznitelik önemi (Carletti vd., 2023'ün sadeleştirilmiş yerel hali). Her ağaçta
        örneğin yolundaki her bölünme, bölünme özniteliğine (1 / yol uzunluğu) × (1 − n_çocuk / n_düğüm) katkı verir:
        kısa yol (daha aykırı) ve örneği küçük tarafa ayıran (dengesiz) bölünme daha büyük katkı. Ağaçlar üzerinden ortalama."""
        X = np.asarray(X, dtype=np.float32)
        n, d = X.shape
        out = np.zeros((n, d), dtype=np.float64)
        for est, feats in zip(self.m.estimators_, self.m.estimators_features_):
            tr = est.tree_
            P = est.decision_path(X[:, feats]).tocsr()
            depth = np.diff(P.indptr) - 1  # yol üzerindeki bölünme sayısı
            w = 1.0 / np.maximum(depth, 1)
            rows = np.repeat(np.arange(n), np.diff(P.indptr))
            nodes = P.indices  # her satırda kökten yaprağa artan düğüm numaraları (sklearn: çocuk no > ebeveyn no)
            nxt = np.r_[nodes[1:], -1]
            last = np.r_[rows[1:] != rows[:-1], True]  # satırın son düğümü (yaprak)
            f = tr.feature[nodes]
            m = (f >= 0) & ~last
            ns = tr.n_node_samples
            imb = 1.0 - ns[nxt[m]] / ns[nodes[m]]
            np.add.at(out, (rows[m], np.asarray(feats)[f[m]]), w[rows[m]] * imb)
        return out / len(self.m.estimators_)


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
        self._last = (ol, orr, auto)
        return np.maximum.reduce([ol.sum(1), orr.sum(1), auto.sum(1)])

    def explain(self, X):
        """AS5: ECOD'un kendi boyut katkıları — skoru belirleyen (en büyük toplamlı) kuyruk seçeneğinin boyut bazlı −log olasılıkları."""
        self.score(X)
        ol, orr, auto = self._last
        k = np.argmax(np.stack([ol.sum(1), orr.sum(1), auto.sum(1)], 1), 1)
        C = np.stack([ol, orr, auto], 0)
        return C[k, np.arange(len(k))]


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

    def explain(self, X):
        return np.abs(np.asarray(X, dtype=np.float64))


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

    def score_last(self, X, L):
        """K65 V23: düzleştirilmiş sekans girdisinde (N, L*d) yalnız son pencerenin ortalama kare hatası."""
        torch = self.torch
        self.net.eval()
        X = torch.as_tensor(np.asarray(X, dtype=np.float32))
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 65536):
                b = X[i:i + 65536]
                e = (self.net(b) - b) ** 2
                out.append(e.reshape(len(b), L, -1)[:, -1, :].mean(1).numpy())
        return np.concatenate(out) if out else np.array([])

    def explain(self, X):
        """AS5: öznitelik başına kare yeniden yapılandırma hatası (LSTM'de zaman üzerinden ortalama)."""
        torch = self.torch
        self.net.eval()
        X = torch.as_tensor(np.asarray(X, dtype=np.float32))
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 8192):
                b = X[i:i + 8192]
                e = (self.net(b) - b) ** 2
                out.append((e.mean(1) if e.dim() == 3 else e).numpy())
        return np.concatenate(out).astype(np.float64) if out else np.zeros((0, 0))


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

    def score_last(self, X, L=None):
        """K65 V23: (N, L, d) sekansta yalnız son adımın ortalama kare yeniden yapılandırma hatası."""
        torch = self.torch
        self.net.eval()
        X = torch.as_tensor(np.asarray(X, dtype=np.float32))
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 8192):
                b = X[i:i + 8192]
                out.append(((self.net(b) - b) ** 2)[:, -1, :].mean(1).numpy())
        return np.concatenate(out) if out else np.array([])


class DeepSVDD(DenseAE):
    """K65 V24: Deep SVDD (Ruff vd., ICML 2018), tek sınıf hedefi. Ağ sapmasız (hiperküre çöküşünü önlemek için),
    merkez c ilk ileri geçişin ortalaması (|c_j| < 0,1 ise +-0,1); skor = ||phi(x) - c||^2. Eğitim bütçesi ve erken
    durdurma DenseAE ile aynı (K50); doğrulama ölçütü ortalama uzaklık."""
    name = "dsvdd"

    def _net(self, d):
        nn = self.torch.nn
        return nn.Sequential(nn.Linear(d, 64, bias=False), nn.LeakyReLU(), nn.Linear(64, 32, bias=False), nn.LeakyReLU(),
                             nn.Linear(32, 16, bias=False))

    def fit(self, X, Xval):
        torch = self.torch = _torch_setup(self.seed)
        X = torch.as_tensor(np.asarray(X, dtype=np.float32))
        V = torch.as_tensor(np.asarray(Xval, dtype=np.float32))
        self.net = self._net(X.shape[1])
        self.net.eval()
        with torch.no_grad():
            n0 = min(len(X), 200000)
            c = torch.cat([self.net(X[i:min(i + 65536, n0)]) for i in range(0, n0, 65536)]).mean(0)
            small = c.abs() < 0.1
            c[small & (c < 0)] = -0.1
            c[small & (c >= 0)] = 0.1
        self.c = c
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
                loss = ((self.net(b) - self.c) ** 2).sum(1).mean()
                loss.backward()
                opt.step()
            v = float(self.score(V).mean())
            self.history.append(v)
            _log(f"[{self.name}] epoch {ep + 1}/{max_ep} val_dist={v:.6f} ({time.strftime('%H:%M:%S')})")
            if v < best - 1e-9:
                best, bad = v, 0
                self.best_state = {k: t_.clone() for k, t_ in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= pat:
                    break
        if not hasattr(self, "best_state"):
            raise RuntimeError(f"doğrulama uzaklığı hiç iyileşmedi / NaN: ilk değerler {self.history[:3]}")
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
                out.append(((self.net(X[i:i + 65536]) - self.c) ** 2).sum(1).numpy())
        return np.concatenate(out) if out else np.array([])


class SeqDenseAE(DenseAE):
    """K65 B8: son L pencere düzleştirilerek (N, L·d) yoğun otomatik kodlayıcıya verilir; mimari ve eğitim DenseAE ile aynı.
    LSTM-AE ile aynı geçmişi görür ama tekrarlayan yapı yoktur (mimari ↔ geçmiş uzunluğu ayrıştırması)."""
    name = "aeseq"


def make(name: str, seed: int, epochs: int = 50, patience: int = 5):
    cls = {"if": IFDetector, "ecod": ECODDetector, "ae": DenseAE, "lstm": LSTMAE, "maxz": MaxZDetector, "aeseq": SeqDenseAE,
           "dsvdd": DeepSVDD}[name]
    if name == "dsvdd":  # K65 V24: Ruff vd. önerisine yakın öğrenme oranı ve ağırlık sönümü
        return cls(seed, epochs=epochs, patience=patience, lr=1e-4, wd=1e-6)
    if name in ("ae", "lstm", "aeseq"):
        return cls(seed, epochs=epochs, patience=patience)
    return cls(seed)
