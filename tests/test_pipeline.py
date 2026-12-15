import numpy as np
import pandas as pd
import pytest

from src.data_processing import chronological_split
from src.evaluate import cost_breakdown, threshold_metrics, recall_at_fpr
from src.features import build_features, FEATURES, PCA_COLS


def _toy(n=500, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=PCA_COLS)
    df.insert(0, "Time", np.sort(rng.integers(0, 172800, n)).astype(float))
    df["Amount"] = rng.exponential(80, n).round(2)
    df["Class"] = (rng.random(n) < 0.05).astype(int)
    return df


def test_features_present_and_finite():
    fe = build_features(_toy())
    assert set(FEATURES) <= set(fe.columns)
    assert np.isfinite(fe[FEATURES].to_numpy()).all()


def test_stream_features_use_only_past():
    """Modifier une transaction future ne doit pas changer les variables des transactions passées."""
    df = _toy()
    a = build_features(df)
    df2 = df.copy(); df2.loc[df2.index[-1], "Amount"] = 1e6
    b = build_features(df2)
    cols = ["tx_count_60s", "tx_count_10min", "secs_since_prev", "amount_vs_rolling_mean"]
    pd.testing.assert_frame_equal(a[cols].iloc[:-1], b[cols].iloc[:-1])


def test_chronological_split_no_overlap():
    tr, va, te = chronological_split(_toy(2000))
    assert tr.Time.max() < va.Time.min() <= va.Time.max() < te.Time.min()
    assert len(tr) + len(va) + len(te) == 2000


def test_cost_breakdown():
    y = np.array([1, 1, 0, 0]); pred = np.array([1, 0, 1, 0]); amt = np.array([100, 200, 10, 10])
    c = cost_breakdown(y, pred, amt)
    assert c["cost_fn"] == 200 and c["cost_no_model"] == 300
    m = threshold_metrics(y, np.array([0.9, 0.1, 0.8, 0.2]), 0.5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 1)


def test_recall_at_fpr():
    y = np.array([0] * 1000 + [1] * 10); s = np.r_[np.linspace(0, 0.5, 1000), np.linspace(0.6, 1, 10)]
    assert recall_at_fpr(y, s, 0.001) == 1.0


@pytest.mark.skipif(not __import__("pathlib").Path("models/fraud_model.joblib").exists(), reason="modèle non entraîné")
def test_online_scorer_matches_batch():
    """Les variables calculées en ligne (buffer) doivent égaler celles du batch."""
    from src.predict import FraudScorer
    df = build_features(_toy(300))
    sc = FraudScorer(explain=False)
    online = pd.concat([sc.prepare(r) for r in df.to_dict("records")], ignore_index=True)
    np.testing.assert_allclose(online[FEATURES].to_numpy(), df[FEATURES].to_numpy(), rtol=1e-9, atol=1e-9)
