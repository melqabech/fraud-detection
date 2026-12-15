"""Phase finale — Système de scoring transaction par transaction.

Reçoit une transaction -> prépare ses variables (y compris le contexte du flux,
maintenu dans un buffer des 10 dernières minutes) -> score -> décision -> explication.
Système EXPÉRIMENTAL sur données publiques : ne pas présenter comme opérationnel.
"""
from collections import deque

import joblib
import numpy as np
import pandas as pd

from . import config
from .features import FEATURES, PCA_COLS


class FraudScorer:
    def __init__(self, model_path=config.MODELS_DIR / "fraud_model.joblib", explain=True):
        art = joblib.load(model_path)
        self.model, self.features, self.thr = art["model"], art["features"], art["thresholds"]
        self.alert_thr = self.thr["cout_minimal_robuste"]
        self.block_thr = self.thr["blocage_precision97"]
        self.buffer = deque()          # (Time, Amount) des 10 dernières minutes
        self._last_t, self._prev_t = None, None   # dernier instant vu / instant distinct précédent
        self.explainer = None
        if explain:
            import shap
            self.explainer = shap.TreeExplainer(self.model.named_steps["model"])

    # ---------------------------------------------------------- features
    def _stream_features(self, t, amount):
        while self.buffer and self.buffer[0][0] < t - 600:
            self.buffer.popleft()
        past = [(bt, ba) for bt, ba in self.buffer if bt < t]
        n10 = len(past)
        n60 = sum(1 for bt, _ in past if bt >= t - 60)
        if self._last_t is None:
            ref = None
        elif t > self._last_t:
            ref = self._last_t
        else:                                   # même seconde que la transaction précédente
            ref = self._prev_t
        secs = t - ref if ref is not None else 0.0
        if self._last_t is None or t > self._last_t:
            self._prev_t, self._last_t = self._last_t, t
        mean10 = np.mean([a for _, a in past]) if past else np.nan
        ratio = amount / (mean10 + 1.0) if past else 1.0
        return {"tx_count_60s": n60, "tx_count_10min": n10, "secs_since_prev": secs,
                "amount_vs_rolling_mean": ratio}

    def prepare(self, tx: dict) -> pd.DataFrame:
        t, amount = float(tx["Time"]), float(tx["Amount"])
        hour = (t % 86400) / 3600
        row = {c: float(tx[c]) for c in PCA_COLS}
        row.update({"hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24),
                    "is_night": int(hour < 6), "log_amount": np.log1p(amount),
                    "amount_is_zero": int(amount == 0), "amount_le_1": int(amount <= 1)})
        row.update(self._stream_features(t, amount))
        self.buffer.append((t, amount))
        return pd.DataFrame([row])[self.features]

    # ---------------------------------------------------------- scoring
    def decide(self, score):
        if score >= self.block_thr:
            return "BLOQUER_ET_CONTACTER_CLIENT"
        if score >= self.alert_thr:
            return "ALERTE_INVESTIGATION"
        return "ACCEPTER"

    def score(self, tx: dict, top_k=5) -> dict:
        X = self.prepare(tx)
        p = float(self.model.predict_proba(X)[:, 1][0])
        out = {"score": p, "decision": self.decide(p),
               "seuil_alerte": self.alert_thr, "seuil_blocage": self.block_thr}
        if self.explainer is not None and out["decision"] != "ACCEPTER":
            Xt = self.model[:-1].transform(X) if len(self.model.steps) > 1 and hasattr(self.model[:-1], "transform") else X
            sv = self.explainer(Xt)
            vals = sv.values[0] if sv.values.ndim == 2 else sv.values[0, :, 1]
            order = np.argsort(-np.abs(vals))[:top_k]
            out["facteurs"] = [{"variable": self.features[i], "valeur": float(X.iloc[0, i]),
                                "contribution_shap": float(vals[i])} for i in order]
        return out


if __name__ == "__main__":
    df = pd.read_csv(config.RAW_PATH, nrows=0)
    from .prepare import load_splits
    te = load_splits()["test"]
    scorer = FraudScorer()
    # amorcer le buffer avec les 10 min précédant la transaction d'exemple
    ex = te[te.Class == 1].iloc[0]
    for _, r in te[(te.Time >= ex.Time - 600) & (te.Time < ex.Time)].iterrows():
        scorer.buffer.append((r.Time, r.Amount))
    import json
    print(json.dumps(scorer.score(ex.to_dict()), indent=2, ensure_ascii=False))
