"""Chargement, contrôle qualité et découpage chronologique."""
import pandas as pd

from . import config


def load_raw(path=config.RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    expected = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]
    missing = set(expected) - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes : {missing}")
    return df


def quality_report(df: pd.DataFrame) -> dict:
    return {
        "n_rows": len(df),
        "n_missing": int(df.isna().sum().sum()),
        "n_duplicated_rows": int(df.duplicated().sum()),
        "n_fraud": int(df[config.TARGET].sum()),
        "fraud_rate": float(df[config.TARGET].mean()),
        "n_amount_zero": int((df["Amount"] == 0).sum()),
        "period_hours": float(df["Time"].max() / 3600),
    }


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Tri chronologique. Les doublons exacts sont conservés : en production on ne
    pourrait pas les supprimer avant le scoring, et ils peuvent être de vraies
    transactions répétées. Ils ne traversent pas les splits car on découpe sur Time."""
    return df.sort_values("Time", kind="mergesort").reset_index(drop=True)


def chronological_split(df: pd.DataFrame, train_frac=config.TRAIN_FRAC, valid_frac=config.VALID_FRAC):
    """Découpage par ordre temporel : train (passé) -> valid -> test (futur).
    La coupure se fait sur une valeur de Time pour qu'aucune seconde ne soit partagée."""
    df = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    n = len(df)
    t1 = df["Time"].iloc[int(n * train_frac)]
    t2 = df["Time"].iloc[int(n * (train_frac + valid_frac))]
    train = df[df["Time"] < t1].copy()
    valid = df[(df["Time"] >= t1) & (df["Time"] < t2)].copy()
    test = df[df["Time"] >= t2].copy()
    return train, valid, test
