"""Feature engineering.

Le dataset ULB ne contient PAS d'identifiant client : impossible de construire des
variables comportementales par client (écart au montant habituel, fréquence
par carte, etc.). On construit uniquement des variables disponibles au moment de
la transaction :
  * temporelles : heure du jour (cyclique), indicateur de nuit ;
  * montant : log, indicateurs de petits montants ;
  * contexte global du flux (calculé uniquement sur le passé) : nombre de
    transactions dans les 60 s / 10 min précédentes, temps depuis la transaction
    précédente, ratio montant / moyenne glissante des montants récents.
"""
import numpy as np
import pandas as pd

PCA_COLS = [f"V{i}" for i in range(1, 29)]
ENGINEERED = [
    "hour_sin", "hour_cos", "is_night", "log_amount", "amount_is_zero",
    "amount_le_1", "tx_count_60s", "tx_count_10min", "secs_since_prev",
    "amount_vs_rolling_mean",
]
FEATURES = PCA_COLS + ENGINEERED


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    hour = (out["Time"] % 86400) / 3600.0   # Time = secondes depuis la 1re transaction
    out["hour"] = hour
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["is_night"] = ((hour >= 0) & (hour < 6)).astype(int)
    return out


def add_amount_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["log_amount"] = np.log1p(out["Amount"])
    out["amount_is_zero"] = (out["Amount"] == 0).astype(int)
    out["amount_le_1"] = (out["Amount"] <= 1).astype(int)
    return out


def add_stream_features(df: pd.DataFrame) -> pd.DataFrame:
    """Variables de contexte du flux, calculées strictement sur le passé
    (fenêtres [t - w, t) ; la transaction courante et les simultanées sont exclues)."""
    out = df.sort_values("Time", kind="mergesort").copy()
    t = out["Time"].to_numpy()
    left60 = np.searchsorted(t, t - 60, side="left")
    left600 = np.searchsorted(t, t - 600, side="left")
    first_same = np.searchsorted(t, t, side="left")
    out["tx_count_60s"] = first_same - left60
    out["tx_count_10min"] = first_same - left600
    prev_t = np.where(first_same > 0, t[np.maximum(first_same - 1, 0)], np.nan)
    out["secs_since_prev"] = np.nan_to_num(t - prev_t, nan=0.0)
    # moyenne glissante des montants sur les 10 min précédentes
    csum = np.concatenate([[0.0], np.cumsum(out["Amount"].to_numpy())])
    s = csum[first_same] - csum[left600]
    cnt = first_same - left600
    roll_mean = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
    ratio = out["Amount"].to_numpy() / (roll_mean + 1.0)
    out["amount_vs_rolling_mean"] = np.nan_to_num(ratio, nan=1.0)
    return out.loc[df.index]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Applique le feature engineering. Doit être appelé sur le flux complet trié
    (les variables de flux n'utilisent que le passé, donc aucune fuite)."""
    out = add_time_features(df)
    out = add_amount_features(out)
    out = add_stream_features(out)
    return out


FEATURE_DICTIONARY = {
    "V1..V28": "Composantes PCA anonymisées fournies par le dataset (aucune interprétation métier directe)",
    "hour_sin / hour_cos": "Encodage cyclique de l'heure de la journée (Time modulo 24 h)",
    "is_night": "1 si la transaction a lieu entre 0 h et 6 h (heure relative du dataset)",
    "log_amount": "log(1 + Amount) : réduit l'asymétrie du montant",
    "amount_is_zero": "1 si Amount = 0 (transactions de vérification de carte possibles)",
    "amount_le_1": "1 si 0 < Amount <= 1 ou Amount = 0 : micro-transactions de test de carte, taux de fraude ~3x la moyenne",
    "tx_count_60s": "Nombre de transactions (toutes cartes) dans les 60 s précédentes : charge du flux",
    "tx_count_10min": "Nombre de transactions dans les 10 min précédentes",
    "secs_since_prev": "Secondes depuis la transaction précédente dans le flux",
    "amount_vs_rolling_mean": "Montant / (moyenne des montants des 10 min précédentes + 1)",
}
