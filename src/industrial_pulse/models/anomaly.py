"""Novelty / anomaly detectors with a common interface: larger score = more abnormal.

All detectors are fitted on healthy-proxy rows (true RUL > 80 cycles) of engines whose labels
are revealed. Scores are raw anomaly scores, not probabilities.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


class Detector:
    name = "base"
    max_fit_rows: int | None = None

    def __init__(self, seed: int = 42, **params: Any):
        self.seed = seed
        self.params = params

    def _subsample(self, X: np.ndarray) -> np.ndarray:
        if self.max_fit_rows and len(X) > self.max_fit_rows:
            idx = np.random.default_rng(self.seed).choice(len(X), self.max_fit_rows, replace=False)
            return X[idx]
        return X

    def fit(self, X: np.ndarray) -> Detector:
        raise NotImplementedError

    def score(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class IsolationForestDetector(Detector):
    name = "isolation_forest"

    def fit(self, X):
        self.model = IsolationForest(
            n_estimators=self.params.get("n_estimators", 300), random_state=self.seed, n_jobs=4
        ).fit(X)
        return self

    def score(self, X):
        return -self.model.score_samples(X)  # inverted: larger = more abnormal


class OneClassSVMDetector(Detector):
    name = "one_class_svm"
    max_fit_rows = 4000

    def fit(self, X):
        self.scaler = StandardScaler().fit(X)
        self.model = OneClassSVM(
            nu=self.params.get("nu", 0.05), gamma=self.params.get("gamma", "scale")
        ).fit(self.scaler.transform(self._subsample(X)))
        return self

    def score(self, X):
        return -self.model.score_samples(self.scaler.transform(X))


class LOFDetector(Detector):
    name = "lof"
    max_fit_rows = 8000

    def fit(self, X):
        self.model = LocalOutlierFactor(
            n_neighbors=self.params.get("n_neighbors", 35), novelty=True
        ).fit(self._subsample(X))
        return self

    def score(self, X):
        return -self.model.score_samples(X)


class KMeansDistanceDetector(Detector):
    """Distance to the nearest centroid of K-Means fitted on healthy rows."""

    name = "kmeans_distance"

    def fit(self, X):
        self.model = KMeans(
            n_clusters=self.params.get("k", 3), n_init=10, random_state=self.seed
        ).fit(X)
        return self

    def score(self, X):
        return self.model.transform(X).min(axis=1)


class DenseAutoencoderDetector(Detector):
    """Dense autoencoder; anomaly score = per-row reconstruction MSE."""

    name = "dense_autoencoder"

    def fit(self, X):
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        d = X.shape[1]
        h = self.params.get("hidden", 32)
        z = self.params.get("latent", 8)
        self.net = nn.Sequential(
            nn.Linear(d, h),
            nn.ReLU(),
            nn.Linear(h, z),
            nn.ReLU(),
            nn.Linear(z, h),
            nn.ReLU(),
            nn.Linear(h, d),
        )
        self._train(torch.from_numpy(X.astype(np.float32)), lambda xb: (self.net(xb), xb))
        return self

    def _train(self, X, forward, epochs=None, bs=256):
        import torch

        opt = torch.optim.AdamW(self.net.parameters(), lr=self.params.get("lr", 1e-3))
        gen = torch.Generator().manual_seed(self.seed)
        for _ in range(epochs or self.params.get("epochs", 30)):
            self.net.train()
            perm = torch.randperm(len(X), generator=gen)
            for i in range(0, len(X), bs):
                xb = X[perm[i : i + bs]]
                rec, target = forward(xb)
                loss = ((rec - target) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()

    def score(self, X):
        return self.per_feature_error(X).mean(axis=1)

    def per_feature_error(self, X) -> np.ndarray:
        import torch

        self.net.eval()
        with torch.no_grad():
            x = torch.from_numpy(X.astype(np.float32))
            return ((self.net(x) - x) ** 2).numpy()


class LSTMAutoencoderDetector(DenseAutoencoderDetector):
    """LSTM autoencoder on healthy past-only windows; masked reconstruction error.

    fit/score take (X, mask) tuples of windows from `make_windows`.
    """

    name = "lstm_autoencoder"

    def fit(self, data):
        import torch
        from torch import nn

        X, M = data
        torch.manual_seed(self.seed)
        c = X.shape[2]
        h = self.params.get("hidden", 32)

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.enc = nn.LSTM(c, h, batch_first=True)
                self.dec = nn.LSTM(h, h, batch_first=True)
                self.out = nn.Linear(h, c)

            def forward(self, x):
                _, (hn, _) = self.enc(x)
                rep = hn[-1].unsqueeze(1).expand(-1, x.size(1), -1)
                y, _ = self.dec(rep)
                return self.out(y)

        self.net = Net()
        Xt = torch.from_numpy(X)
        Mt = torch.from_numpy(M).unsqueeze(-1).float()
        data_t = torch.cat([Xt, Mt], dim=-1)

        def forward(xb):
            x, m = xb[..., :-1], xb[..., -1:]
            return self.net(x) * m, x * m

        self._train(data_t, forward)
        return self

    def score(self, data):
        import torch

        X, M = data
        self.net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 2048):
                x = torch.from_numpy(X[i : i + 2048])
                m = torch.from_numpy(M[i : i + 2048]).float()
                err = ((self.net(x) - x) ** 2).mean(-1) * m
                out.append((err.sum(1) / m.sum(1).clamp(min=1)).numpy())
        return np.concatenate(out)


DETECTORS = {
    cls.name: cls
    for cls in (
        IsolationForestDetector,
        OneClassSVMDetector,
        LOFDetector,
        KMeansDistanceDetector,
        DenseAutoencoderDetector,
        LSTMAutoencoderDetector,
    )
}
