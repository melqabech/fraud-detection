"""Phases 4-5 : modèles supervisés de référence, étude du déséquilibre, optimisation.

Usage : python -m src.train baseline|imbalance|tune|final
"""
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV, cross_val_score

from . import config
from .evaluate import ranking_metrics
from .features import FEATURES, PCA_COLS
from .modeling import make_pipeline
from .prepare import load_splits

RAW_FEATURES = PCA_COLS + ["Amount"]
TSCV = TimeSeriesSplit(n_splits=4)


def _xy(d, feats):
    return d[feats], d[config.TARGET].to_numpy()


def _spw(y):
    return float((y == 0).sum() / max((y == 1).sum(), 1))


def baseline():
    s = load_splits()
    rows = []
    for feats_name, feats in [("brutes (V1-V28 + Amount)", RAW_FEATURES), ("enrichies", FEATURES)]:
        Xtr, ytr = _xy(s["train"], feats)
        Xva, yva = _xy(s["valid"], feats)
        for m in ["logreg", "rf", "xgb", "lgbm"]:
            t0 = time.time()
            pipe = make_pipeline(m, "none").fit(Xtr, ytr)
            sc = pipe.predict_proba(Xva)[:, 1]
            r = {"features": feats_name, "model": m, **ranking_metrics(yva, sc),
                 "fit_seconds": round(time.time() - t0, 1)}
            rows.append(r); print(r)
    df = pd.DataFrame(rows)
    df.to_csv(config.TABLES_DIR / "baseline_valid.csv", index=False)
    return df


def imbalance():
    s = load_splits()
    Xtr, ytr = _xy(s["train"], FEATURES)
    Xva, yva = _xy(s["valid"], FEATURES)
    spw = _spw(ytr)
    grid = {
        "logreg": ["none", "class_weight", "undersampling", "oversampling", "smote", "borderline_smote"],
        "xgb": ["none", "class_weight", "undersampling", "oversampling", "smote", "borderline_smote", "focal_loss"],
        "lgbm": ["none", "class_weight", "undersampling", "oversampling", "smote", "borderline_smote"],
        "rf": ["none", "class_weight", "undersampling"],
    }
    rows = []
    for m, strategies in grid.items():
        for st in strategies:
            t0 = time.time()
            pipe = make_pipeline(m, st, spw=spw)
            cv = cross_val_score(pipe, Xtr, ytr, cv=TSCV, scoring="average_precision", n_jobs=1)
            pipe.fit(Xtr, ytr)
            sc = pipe.predict_proba(Xva)[:, 1]
            r = {"model": m, "strategy": st, "cv_pr_auc_mean": cv.mean(), "cv_pr_auc_std": cv.std(),
                 **{f"valid_{k}": v for k, v in ranking_metrics(yva, sc).items()},
                 "seconds": round(time.time() - t0, 1)}
            rows.append(r); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(config.TABLES_DIR / "imbalance_study.csv", index=False)
    return df


SEARCH_SPACES = {
    "xgb": {
        "model__max_depth": randint(3, 9),
        "model__learning_rate": loguniform(0.01, 0.2),
        "model__n_estimators": randint(200, 800),
        "model__min_child_weight": randint(1, 10),
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.5, 0.5),
        "model__reg_alpha": loguniform(1e-3, 10),
        "model__reg_lambda": loguniform(1e-2, 50),
    },
    "lgbm": {
        "model__num_leaves": randint(8, 64),
        "model__learning_rate": loguniform(0.01, 0.2),
        "model__n_estimators": randint(200, 800),
        "model__min_child_samples": randint(10, 100),
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.5, 0.5),
        "model__reg_alpha": loguniform(1e-3, 10),
        "model__reg_lambda": loguniform(1e-2, 50),
    },
    "logreg": {"model__C": loguniform(1e-3, 10)},
}


def tune(candidates=(("xgb", "class_weight"), ("lgbm", "undersampling"), ("logreg", "class_weight")), n_iter=25):
    s = load_splits()
    Xtr, ytr = _xy(s["train"], FEATURES)
    Xva, yva = _xy(s["valid"], FEATURES)
    spw = _spw(ytr)
    rows, best = [], {}
    for m, st in candidates:
        t0 = time.time()
        space = dict(SEARCH_SPACES[m])
        if st == "class_weight" and m in ("xgb", "lgbm"):
            space["model__scale_pos_weight"] = loguniform(1, spw)
        search = RandomizedSearchCV(make_pipeline(m, st, spw=spw), space, n_iter=n_iter if m != "logreg" else 12,
                                    scoring="average_precision", cv=TSCV, random_state=config.RANDOM_STATE,
                                    n_jobs=1, refit=True)
        search.fit(Xtr, ytr)
        sc = search.best_estimator_.predict_proba(Xva)[:, 1]
        r = {"model": m, "strategy": st, "cv_pr_auc_best": search.best_score_,
             **{f"valid_{k}": v for k, v in ranking_metrics(yva, sc).items()},
             "best_params": json.dumps({k.replace("model__", ""): (float(v) if isinstance(v, (float, np.floating)) else int(v))
                                        for k, v in search.best_params_.items()}),
             "minutes": round((time.time() - t0) / 60, 1)}
        rows.append(r); print(r, flush=True)
        best[f"{m}__{st}"] = search.best_estimator_
    df = pd.DataFrame(rows)
    df.to_csv(config.TABLES_DIR / "tuning_results.csv", index=False)
    joblib.dump(best, config.MODELS_DIR / "tuned_candidates.joblib")
    return df


def focal_only():
    """Ré-exécute uniquement la ligne focal loss de l'étude et met à jour la table."""
    s = load_splits()
    Xtr, ytr = _xy(s["train"], FEATURES); Xva, yva = _xy(s["valid"], FEATURES)
    pipe = make_pipeline("xgb", "focal_loss")
    cv = cross_val_score(pipe, Xtr, ytr, cv=TSCV, scoring="average_precision")
    pipe.fit(Xtr, ytr); sc = pipe.predict_proba(Xva)[:, 1]
    df = pd.read_csv(config.TABLES_DIR / "imbalance_study.csv")
    m = (df.model == "xgb") & (df.strategy == "focal_loss")
    df.loc[m, "cv_pr_auc_mean"], df.loc[m, "cv_pr_auc_std"] = cv.mean(), cv.std()
    for k, v in ranking_metrics(yva, sc).items():
        df.loc[m, f"valid_{k}"] = v
    df.to_csv(config.TABLES_DIR / "imbalance_study.csv", index=False)
    print(df[m].T)


if __name__ == "__main__":
    {"baseline": baseline, "imbalance": imbalance, "tune": tune, "focal": focal_only}[sys.argv[1]]()
