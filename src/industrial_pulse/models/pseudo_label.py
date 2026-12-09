"""Confidence-weighted K-Means pseudo-labelling (Task 2, mandatory algorithm).

Cluster IDs have no inherent health meaning: each cluster is mapped to a class using ONLY the
revealed labels, with minimum support and purity; everything else abstains. Confidence
c = purity x margin is a heuristic, not a calibrated probability.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.cluster import KMeans

EPS = 1e-12


@dataclass
class ClusterMap:
    label: int | None  # None = abstain
    purity: float
    n_labeled: int
    n_engines: int
    distance_p95: float


@dataclass
class KMeansPseudoLabeler:
    k: int = 3
    min_support: int = 5
    min_engines: int = 2
    min_purity: float = 0.8
    min_margin: float = 0.1
    n_init: int = 10
    seed: int = 42
    kmeans_: KMeans | None = None
    clusters_: dict[int, ClusterMap] = field(default_factory=dict)

    def fit(
        self, X_all: np.ndarray, X_lab: np.ndarray, y_lab: np.ndarray, eng_lab
    ) -> KMeansPseudoLabeler:
        """Fit K-Means on labelled+unlabelled TRAIN inputs; map clusters with revealed labels."""
        self.kmeans_ = KMeans(n_clusters=self.k, n_init=self.n_init, random_state=self.seed)
        assign_all = self.kmeans_.fit_predict(X_all)
        d_all = self.kmeans_.transform(X_all)
        assign_lab = self.kmeans_.predict(X_lab)
        y_lab = np.asarray(y_lab).astype(int)
        eng_lab = np.asarray(eng_lab)
        self.clusters_ = {}
        for c in range(self.k):
            members = assign_all == c
            p95 = float(np.percentile(d_all[members, c], 95)) if members.any() else 0.0
            sel = assign_lab == c
            n = int(sel.sum())
            if n == 0:
                self.clusters_[c] = ClusterMap(None, 0.0, 0, 0, p95)
                continue
            counts = np.bincount(y_lab[sel], minlength=2)
            majority = int(counts.argmax())
            purity = float(counts[majority] / n)
            n_eng = int(len(np.unique(eng_lab[sel])))
            ok = n >= self.min_support and n_eng >= self.min_engines and purity >= self.min_purity
            self.clusters_[c] = ClusterMap(majority if ok else None, purity, n, n_eng, p95)
        return self

    def assign(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Pseudo-label rows. Returns label (-1 = abstain), confidence, margin, distances."""
        d = self.kmeans_.transform(X)
        order = np.argsort(d, axis=1)
        c1 = order[:, 0]
        d1 = d[np.arange(len(d)), c1]
        d2 = d[np.arange(len(d)), order[:, 1]] if self.k > 1 else d1
        margin = np.clip((d2 - d1) / (d2 + EPS), 0.0, 1.0)
        purity = np.array([self.clusters_[c].purity for c in c1])
        mapped = np.array(
            [-1 if self.clusters_[c].label is None else self.clusters_[c].label for c in c1]
        )
        p95 = np.array([self.clusters_[c].distance_p95 for c in c1])
        reason = np.full(len(X), "accepted", dtype=object)
        reason[margin < self.min_margin] = "low_margin"
        reason[d1 > p95] = "far_from_centroid"
        reason[mapped == -1] = "unmapped_cluster"
        accept = reason == "accepted"
        label = np.where(accept, mapped, -1)
        conf = np.where(accept, purity * margin, 0.0)
        return {
            "cluster": c1,
            "d1": d1,
            "d2": d2,
            "margin": margin,
            "purity": purity,
            "confidence": conf,
            "label": label,
            "reason": reason,
        }

    def summary(self) -> list[dict]:
        return [{"cluster": c, **m.__dict__} for c, m in sorted(self.clusters_.items())]


def pseudo_weights(confidence: np.ndarray, scheme: str | float, lam: float = 1.0) -> np.ndarray:
    """Weights for accepted pseudo-labels: a fixed value in (0, 1] or confidence-scaled lam*c."""
    if scheme == "confidence":
        if not 0 < lam <= 1:
            raise ValueError("lambda must be in (0, 1]")
        return np.clip(lam * np.asarray(confidence, float), 0.0, 1.0)
    w = float(scheme)
    if not 0 < w <= 1:
        raise ValueError(f"pseudo weight must be in (0, 1], got {w}")
    return np.full(len(confidence), w)


def cap_pseudo_mass(
    w_pseudo: np.ndarray, labeled_mass: float, max_ratio: float | None
) -> np.ndarray:
    """Scale pseudo weights down so their total is at most max_ratio x labelled mass."""
    if max_ratio is None or w_pseudo.sum() <= max_ratio * labeled_mass:
        return w_pseudo
    return w_pseudo * (max_ratio * labeled_mass / w_pseudo.sum())


def weighted_loss(losses, weights) -> float:
    """sum(w_i * loss_i) / sum(w_i) - the convention used for weighted training."""
    losses, weights = np.asarray(losses, float), np.asarray(weights, float)
    return float((weights * losses).sum() / weights.sum())
