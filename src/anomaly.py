"""Phase 6 — Détection d'anomalies non supervisée / semi-supervisée.

* Isolation Forest : entraîné sur tout le train SANS utiliser les labels (non supervisé).
* LOF (novelty), One-Class SVM, Autoencodeur : entraînés sur des transactions
  légitimes du train uniquement (semi-supervisé : on suppose connaître des
  transactions saines, pas les fraudes).
Hyperparamètres choisis sur la validation (PR-AUC), résultats finaux sur le test.
"""
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import OneClassSVM

from . import config
from .evaluate import ranking_metrics
from .features import PCA_COLS
from .prepare import load_splits

ANOM_FEATURES = PCA_COLS + ["log_amount", "hour_sin", "hour_cos"]
RS = config.RANDOM_STATE


class AutoencoderDetector:
    """Autoencodeur dense (MLP) : score = erreur de reconstruction."""
    def __init__(self, hidden=(16, 8, 16), alpha=1e-4, max_iter=60):
        self.hidden, self.alpha, self.max_iter = hidden, alpha, max_iter

    def fit(self, X):
        self.scaler_ = StandardScaler().fit(X)
        Z = self.scaler_.transform(X)
        self.net_ = MLPRegressor(hidden_layer_sizes=self.hidden, alpha=self.alpha, max_iter=self.max_iter,
                                 early_stopping=True, random_state=RS, learning_rate_init=1e-3, batch_size=512)
        self.net_.fit(Z, Z)
        return self

    def score(self, X):
        Z = self.scaler_.transform(X)
        return ((self.net_.predict(Z) - Z) ** 2).mean(axis=1)


def _fit_score(name, params, Xtr_all, Xtr_legit, X):
    if name == "isolation_forest":
        m = IsolationForest(random_state=RS, n_jobs=4, **params).fit(Xtr_all)
        return m, -m.score_samples(X)
    if name == "lof":
        m = LocalOutlierFactor(novelty=True, n_jobs=4, **params).fit(Xtr_legit[:40000])
        return m, -m.score_samples(X)
    if name == "ocsvm":
        m = OneClassSVM(kernel="rbf", **params).fit(Xtr_legit[:15000])
        return m, -m.score_samples(X)
    if name == "autoencoder":
        m = AutoencoderDetector(**params).fit(Xtr_legit)
        return m, m.score(X)
    raise ValueError(name)


GRIDS = {
    "isolation_forest": [{"n_estimators": n, "max_samples": s} for n in (200, 500) for s in (256, 2048)],
    "lof": [{"n_neighbors": k} for k in (20, 50, 150)],
    "ocsvm": [{"nu": nu, "gamma": g} for nu in (0.005, 0.02) for g in ("scale", 0.01)],
    "autoencoder": [{"hidden": h, "alpha": a} for h in ((16, 8, 16), (24, 12, 24)) for a in (1e-4, 1e-2)],
}


def main():
    s = load_splits()
    scaler = RobustScaler().fit(s["train"][ANOM_FEATURES])
    tr = s["train"]
    rng = np.random.default_rng(RS)
    Xtr_all = scaler.transform(tr[ANOM_FEATURES])
    legit = tr[tr.Class == 0].sample(frac=1.0, random_state=RS)
    Xtr_legit = scaler.transform(legit[ANOM_FEATURES])
    Xva = scaler.transform(s["valid"][ANOM_FEATURES]); yva = s["valid"].Class.to_numpy()
    Xte = scaler.transform(s["test"][ANOM_FEATURES]); yte = s["test"].Class.to_numpy()

    rows, test_scores, valid_scores = [], {}, {}
    for name, grid in GRIDS.items():
        best = None
        for p in grid:
            t0 = time.time()
            m, sv = _fit_score(name, p, Xtr_all, Xtr_legit, Xva)
            ap = ranking_metrics(yva, sv)["pr_auc"]
            rows.append({"model": name, "params": str(p), "valid_pr_auc": ap, "seconds": round(time.time() - t0, 1)})
            print(rows[-1], flush=True)
            if best is None or ap > best[0]:
                best = (ap, p, m, sv)
        ap, p, m, sv = best
        st = -m.score_samples(Xte) if name != "autoencoder" else m.score(Xte)
        valid_scores[name], test_scores[name] = sv, st
    grid_df = pd.DataFrame(rows)
    grid_df.to_csv(config.TABLES_DIR / "anomaly_grid_valid.csv", index=False)
    joblib.dump({"valid": valid_scores, "test": test_scores, "features": ANOM_FEATURES},
                config.PROCESSED_DIR / "anomaly_scores.joblib")
    summ = []
    for name in GRIDS:
        bp = grid_df[grid_df.model == name].sort_values("valid_pr_auc").iloc[-1]
        summ.append({"model": name, "best_params": bp.params,
                     **{f"valid_{k}": v for k, v in ranking_metrics(yva, valid_scores[name]).items()},
                     **{f"test_{k}": v for k, v in ranking_metrics(yte, test_scores[name]).items()}})
    out = pd.DataFrame(summ)
    out.to_csv(config.TABLES_DIR / "anomaly_benchmark.csv", index=False)
    print(out.to_string())


if __name__ == "__main__":
    main()
