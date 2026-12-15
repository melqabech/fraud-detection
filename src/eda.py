"""Phase 2 — Analyse exploratoire spécialisée fraude. Produit figures + tables."""
import json
import numpy as np
import pandas as pd

from . import config
from .data_processing import load_raw, quality_report, clean
from .features import PCA_COLS
from .plotting import plt, save, LEGIT, FRAUD, TEXT2


def main():
    df = clean(load_raw())
    q = quality_report(df)
    (config.TABLES_DIR / "eda_quality.json").write_text(json.dumps(q, indent=2))
    F, T = config.FIG_DIR, config.TABLES_DIR

    # 1. Déséquilibre
    fig, ax = plt.subplots(figsize=(5.5, 3))
    counts = df.Class.value_counts().sort_index()
    ax.barh(["Légitime", "Fraude"], counts.values, color=[LEGIT, FRAUD], height=0.5)
    for i, v in enumerate(counts.values):
        ax.text(v, i, f"  {v:,} ({v/len(df):.3%})".replace(",", " "), va="center", color=TEXT2)
    ax.set_xscale("log"); ax.set_xlabel("Nombre de transactions (échelle log)")
    ax.set_title("Déséquilibre extrême : 1 fraude pour ~578 transactions")
    save(fig, F / "eda_01_class_imbalance.png")

    # 2. Montants
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    bins = np.linspace(0, np.log1p(df.Amount.max()), 60)
    for c, col, lab in [(0, LEGIT, "Légitime"), (1, FRAUD, "Fraude")]:
        axes[0].hist(np.log1p(df.loc[df.Class == c, "Amount"]), bins=bins, density=True,
                     alpha=0.55, color=col, label=lab)
    axes[0].set_xlabel("log(1 + Amount)"); axes[0].set_ylabel("Densité")
    axes[0].set_title("Distribution des montants"); axes[0].legend()
    edges = [-0.01, 0, 1, 2, 10, 50, 100, 500, 1000, 30000]
    labels = ["0", "]0,1]", "]1,2]", "]2,10]", "]10,50]", "]50,100]", "]100,500]", "]500,1000]", ">1000"]
    df["amount_bin"] = pd.cut(df.Amount, edges, labels=labels)
    rate = df.groupby("amount_bin", observed=True).Class.agg(["mean", "sum", "count"])
    axes[1].bar(rate.index.astype(str), rate["mean"] * 100, color=FRAUD, width=0.6)
    axes[1].axhline(df.Class.mean() * 100, color=TEXT2, ls="--", lw=1)
    axes[1].text(len(rate) - 0.5, df.Class.mean() * 100, " moyenne", color=TEXT2, va="bottom", ha="right")
    axes[1].set_ylabel("Taux de fraude (%)"); axes[1].set_title("Taux de fraude par tranche de montant")
    axes[1].tick_params(axis="x", rotation=35)
    save(fig, F / "eda_02_amount.png")
    rate.rename(columns={"mean": "fraud_rate", "sum": "n_fraud", "count": "n_tx"}).to_csv(T / "eda_fraud_rate_by_amount.csv")
    df.groupby("Class").Amount.describe().to_csv(T / "eda_amount_by_class.csv")

    # 3. Temporel
    df["hour_abs"] = (df.Time // 3600).astype(int)
    hourly = df.groupby("hour_abs").Class.agg(["count", "sum"])
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.2), sharex=True)
    axes[0].plot(hourly.index, hourly["count"], color=LEGIT)
    axes[0].set_ylabel("Transactions / heure"); axes[0].set_title("Volume horaire (48 h) : cycle jour/nuit marqué")
    axes[1].bar(hourly.index, hourly["sum"] / hourly["count"] * 100, color=FRAUD, width=0.8)
    axes[1].set_ylabel("Taux de fraude (%)"); axes[1].set_xlabel("Heures depuis la 1re transaction")
    axes[1].set_title("Taux de fraude horaire : pics pendant les heures creuses (nuit)")
    save(fig, F / "eda_03_time.png")
    hourly.to_csv(T / "eda_hourly.csv")

    # 4. Variables PCA : séparation (KS) entre classes
    from scipy.stats import ks_2samp
    ks = pd.Series({c: ks_2samp(df.loc[df.Class == 1, c], df.loc[df.Class == 0, c]).statistic
                    for c in PCA_COLS + ["Amount", "Time"]}).sort_values(ascending=False)
    ks.rename("ks_statistic").to_csv(T / "eda_ks_by_feature.csv")
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.bar(ks.index, ks.values, color=[FRAUD if v > 0.5 else LEGIT for v in ks.values], width=0.7)
    ax.set_ylabel("Statistique KS"); ax.tick_params(axis="x", rotation=90)
    ax.set_title("Pouvoir discriminant univarié (KS fraude vs légitime) — orange : KS > 0,5")
    save(fig, F / "eda_04_ks_features.png")

    top = ks.index[:6]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.5))
    for ax, c in zip(axes.ravel(), top):
        lo, hi = df[c].quantile([0.001, 0.999])
        b = np.linspace(min(lo, df.loc[df.Class == 1, c].min()), hi, 60)
        ax.hist(df.loc[df.Class == 0, c], bins=b, density=True, alpha=0.55, color=LEGIT, label="Légitime")
        ax.hist(df.loc[df.Class == 1, c], bins=b, density=True, alpha=0.55, color=FRAUD, label="Fraude")
        ax.set_title(f"{c} (KS = {ks[c]:.2f})", fontsize=10)
    axes[0, 0].legend()
    fig.suptitle("Variables les plus discriminantes", fontweight="bold")
    fig.tight_layout()
    save(fig, F / "eda_05_top_features.png")

    # 5. Corrélations avec la cible
    corr = df[PCA_COLS + ["Amount", "Time", "Class"]].corr()["Class"].drop("Class").sort_values()
    corr.rename("corr_with_class").to_csv(T / "eda_corr_with_class.csv")
    pca_corr = df[PCA_COLS].corr().abs().to_numpy().copy()
    np.fill_diagonal(pca_corr, 0)
    q["max_abs_corr_between_pca"] = float(pca_corr.max())
    # Doublons
    dups = df[df.duplicated(keep=False)]
    q["n_rows_in_duplicate_groups"] = int(len(dups))
    q["n_fraud_in_duplicates"] = int(dups.Class.sum())
    (config.TABLES_DIR / "eda_quality.json").write_text(json.dumps(q, indent=2))
    print(json.dumps(q, indent=2)); print(ks.head(10)); print(rate)


if __name__ == "__main__":
    main()
