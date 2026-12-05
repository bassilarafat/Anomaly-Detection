"""Anomaly scorers. Convention: fit(X_normal) then score(X) -> higher means more anomalous."""
from __future__ import annotations
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPRegressor
from sklearn.svm import OneClassSVM


class MaxZ:
    """max |z| over the used columns (single column -> a classic 3-sigma style rule)."""
    def fit(self, X, y=None): return self
    def score(self, X): return np.abs(X).max(axis=1)


class Mahalanobis:
    def __init__(self, ridge=1e-3): self.ridge = ridge
    def fit(self, X, y=None):
        self.mu = X.mean(axis=0)
        cov = np.cov(X, rowvar=False) + self.ridge * np.eye(X.shape[1])
        self.P = np.linalg.inv(cov)
        return self
    def score(self, X):
        d = X - self.mu
        return np.sqrt(np.einsum("ij,jk,ik->i", d, self.P, d))


class IForest:
    def __init__(self, n_estimators=300, seed=42):
        self.m = IsolationForest(n_estimators=n_estimators, random_state=seed, n_jobs=1)
    def fit(self, X, y=None): self.m.fit(X); return self
    def score(self, X): return -self.m.score_samples(X)


class OCSVM:
    def __init__(self, nu=0.05): self.m = OneClassSVM(kernel="rbf", gamma="scale", nu=nu)
    def fit(self, X, y=None): self.m.fit(X); return self
    def score(self, X): return -self.m.decision_function(X)


class DenseAE:
    """Autoencoder trained on normal data only; score = mean squared reconstruction error.
    With window features this is the scikit-learn stand-in for the proposal's LSTM Autoencoder."""
    def __init__(self, hidden=(8, 3, 8), seed=42, last_cols=None):
        self.last_cols = last_cols  # score only the newest time step (last k columns of a window)
        self.m = MLPRegressor(hidden_layer_sizes=hidden, activation="tanh", alpha=1e-4,
                              max_iter=2000, random_state=seed, tol=1e-5, n_iter_no_change=30)
    def fit(self, X, y=None): self.m.fit(X, X); return self
    def score(self, X):
        err = (self.m.predict(X) - X) ** 2
        if self.last_cols:
            err = err[:, -self.last_cols:]
        return err.mean(axis=1)


class RF:
    """Supervised reference (needs labels) -> the ceiling an unsupervised detector can be compared to."""
    def __init__(self, seed=42):
        self.m = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=1)
    def fit(self, X, y): self.m.fit(X, y); return self
    def score(self, X): return self.m.predict_proba(X)[:, 1]


class LogReg:
    def __init__(self): self.m = LogisticRegression(class_weight="balanced", max_iter=1000)
    def fit(self, X, y): self.m.fit(X, y); return self
    def score(self, X): return self.m.predict_proba(X)[:, 1]
