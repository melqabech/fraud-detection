"""Métriques adaptées aux classes très déséquilibrées et analyse coût/seuil."""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             roc_curve, confusion_matrix, f1_score, precision_score, recall_score)

from . import config


def recall_at_fpr(y, s, max_fpr=0.001):
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= max_fpr
    return float(tpr[ok].max()) if ok.any() else 0.0


def precision_at_k(y, s, k):
    idx = np.argsort(-s)[:k]
    return float(np.asarray(y)[idx].mean())


def ranking_metrics(y, s) -> dict:
    y = np.asarray(y)
    return {
        "pr_auc": average_precision_score(y, s),
        "roc_auc": roc_auc_score(y, s),
        "recall@fpr0.1%": recall_at_fpr(y, s, 0.001),
        "recall@fpr1%": recall_at_fpr(y, s, 0.01),
        "precision@50": precision_at_k(y, s, 50),
        "precision@100": precision_at_k(y, s, 100),
    }


def threshold_metrics(y, s, thr, amount=None) -> dict:
    y = np.asarray(y)
    pred = (np.asarray(s) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {
        "threshold": thr, "alerts": int(tp + fp), "tp": int(tp), "fp": int(fp),
        "fn": int(fn), "tn": int(tn),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "fpr": fp / max(fp + tn, 1),
    }
    if amount is not None:
        out.update(cost_breakdown(y, pred, amount))
    return out


def fraud_loss(amount):
    return np.maximum(np.asarray(amount) * config.FRAUD_LOSS_RATE, config.MIN_FRAUD_LOSS)


def cost_breakdown(y, pred, amount) -> dict:
    """Coût simulé = pertes des fraudes manquées + coût des alertes.
    HYPOTHÈSES DE SIMULATION (voir config), pas des montants réels."""
    y, pred, amount = map(np.asarray, (y, pred, amount))
    fn_cost = fraud_loss(amount[(y == 1) & (pred == 0)]).sum()
    tp_cost = config.COST_INVESTIGATION * ((y == 1) & (pred == 1)).sum()
    fp_cost = (config.COST_INVESTIGATION + config.COST_FP_FRICTION) * ((y == 0) & (pred == 1)).sum()
    baseline = fraud_loss(amount[y == 1]).sum()  # aucune détection
    total = fn_cost + tp_cost + fp_cost
    return {"cost_fn": float(fn_cost), "cost_alerts": float(tp_cost + fp_cost),
            "total_cost": float(total), "cost_no_model": float(baseline),
            "saving_vs_no_model": float(baseline - total)}


def cost_curve(y, s, amount, thresholds=None) -> pd.DataFrame:
    if thresholds is None:
        thresholds = np.unique(np.quantile(s, np.linspace(0.90, 0.99999, 400)))
    rows = [threshold_metrics(y, s, t, amount) for t in thresholds]
    return pd.DataFrame(rows)


def bootstrap_ci(y, s, metric=average_precision_score, n=500, seed=0):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        vals.append(metric(y[idx], s[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
