"""Fabrique de modèles et de stratégies de gestion du déséquilibre.

Règle anti-fuite : tout rééchantillonnage est placé DANS un pipeline imblearn,
donc appliqué uniquement aux données d'entraînement de chaque fold.
"""
import numpy as np
import xgboost as xgb
from lightgbm import LGBMClassifier
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE, BorderlineSMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from . import config

RS = config.RANDOM_STATE
RATIO = 0.1   # ratio minorité/majorité visé après rééchantillonnage (1 fraude pour 10)


def base_model(name: str, weighted: bool = False, spw: float = 1.0):
    if name == "logreg":
        return LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced" if weighted else None)
    if name == "rf":
        return RandomForestClassifier(n_estimators=150, min_samples_leaf=3, max_features="sqrt", n_jobs=4,
                                      random_state=RS, class_weight="balanced_subsample" if weighted else None)
    if name == "xgb":
        return xgb.XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8,
                                 colsample_bytree=0.8, eval_metric="aucpr", n_jobs=4, random_state=RS,
                                 scale_pos_weight=spw if weighted else 1.0, tree_method="hist")
    if name == "lgbm":
        return LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, n_jobs=4, random_state=RS,
                              scale_pos_weight=spw if weighted else 1.0, verbose=-1)
    raise ValueError(name)


SAMPLERS = {
    "none": None,
    "class_weight": None,
    "undersampling": lambda: RandomUnderSampler(sampling_strategy=RATIO, random_state=RS),
    "oversampling": lambda: RandomOverSampler(sampling_strategy=RATIO, random_state=RS),
    "smote": lambda: SMOTE(sampling_strategy=RATIO, k_neighbors=5, random_state=RS),
    "borderline_smote": lambda: BorderlineSMOTE(sampling_strategy=RATIO, k_neighbors=5, random_state=RS),
}


def make_pipeline(model_name: str, strategy: str, spw: float = 1.0) -> Pipeline:
    steps = []
    if model_name == "logreg":
        steps.append(("scaler", StandardScaler()))   # avant SMOTE : distances sur données standardisées
    if SAMPLERS.get(strategy):
        steps.append(("sampler", SAMPLERS[strategy]()))
    if strategy == "focal_loss":
        steps.append(("model", FocalXGB()))
    else:
        steps.append(("model", base_model(model_name, weighted=(strategy == "class_weight"), spw=spw)))
    return Pipeline(steps)


# ---------------------------------------------------------------- Focal loss
def _focal_grad(z, y, alpha, gamma):
    p = 1.0 / (1.0 + np.exp(-z))
    p = np.clip(p, 1e-7, 1 - 1e-7)
    g1 = alpha * (1 - p) ** gamma * (gamma * p * np.log(p) - (1 - p))
    g0 = (1 - alpha) * p ** gamma * (p - gamma * (1 - p) * np.log(1 - p))
    return np.where(y == 1, g1, g0)


def focal_objective(alpha=0.25, gamma=2.0, eps=1e-4):
    """Focal loss (Lin et al., 2017) pour XGBoost : gradient analytique,
    hessienne par différence finie du gradient."""
    def obj(preds, dtrain):
        y = dtrain.get_label()
        g = _focal_grad(preds, y, alpha, gamma)
        h = (_focal_grad(preds + eps, y, alpha, gamma) - _focal_grad(preds - eps, y, alpha, gamma)) / (2 * eps)
        return g, np.maximum(h, 1e-6)
    return obj


class FocalXGB(ClassifierMixin, BaseEstimator):
    def __init__(self, alpha=0.25, gamma=2.0, n_estimators=400, learning_rate=0.05, max_depth=5):
        self.alpha, self.gamma = alpha, gamma
        self.n_estimators, self.learning_rate, self.max_depth = n_estimators, learning_rate, max_depth

    def fit(self, X, y):
        d = xgb.DMatrix(np.asarray(X, dtype=float), label=np.asarray(y))
        params = {"eta": self.learning_rate, "max_depth": self.max_depth, "subsample": 0.8,
                  "colsample_bytree": 0.8, "base_score": 0.5, "nthread": 4, "seed": RS,
                  "tree_method": "hist", "disable_default_eval_metric": 1}
        self.booster_ = xgb.train(params, d, self.n_estimators, obj=focal_objective(self.alpha, self.gamma))
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        m = self.booster_.predict(xgb.DMatrix(np.asarray(X, dtype=float)), output_margin=True)
        p = 1 / (1 + np.exp(-m))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
