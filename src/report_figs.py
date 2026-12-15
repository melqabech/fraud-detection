"""Figures de synthèse pour le rapport (baseline et étude du déséquilibre)."""
import numpy as np
import pandas as pd

from . import config
from .plotting import plt, save, SERIES, TEXT2

LABELS = {"none": "Aucune", "class_weight": "Pondération", "undersampling": "Sous-échant.",
          "oversampling": "Sur-échant.", "smote": "SMOTE", "borderline_smote": "Borderline-SMOTE",
          "focal_loss": "Focal loss"}
MODELS = {"logreg": "Régression logistique", "rf": "Random Forest", "xgb": "XGBoost", "lgbm": "LightGBM"}


def main():
    d = pd.read_csv(config.TABLES_DIR / "imbalance_study.csv")
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.8), sharey=True)
    for ax, (m, lab) in zip(axes, MODELS.items()):
        g = d[d.model == m]
        x = np.arange(len(g))
        ax.bar(x - 0.18, g.cv_pr_auc_mean, 0.34, yerr=g.cv_pr_auc_std, color=SERIES[0],
               error_kw={"elinewidth": 1, "ecolor": TEXT2, "capsize": 2}, label="CV temporelle (train, 4 folds)")
        ax.bar(x + 0.18, g.valid_pr_auc, 0.34, color=SERIES[1], label="Validation")
        ax.set_xticks(x, [LABELS[s] for s in g.strategy], rotation=55, ha="right", fontsize=8)
        ax.set_title(lab, fontsize=11); ax.set_ylim(0, 1)
    axes[0].set_ylabel("PR-AUC")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2)
    fig.suptitle("Stratégies de gestion du déséquilibre — PR-AUC (barre d'erreur = écart-type entre folds)",
                 fontweight="bold", y=1.04)
    save(fig, config.FIG_DIR / "imb_01_strategies.png")

    b = pd.read_csv(config.TABLES_DIR / "baseline_valid.csv")
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.arange(4)
    for i, (fs, g) in enumerate(b.groupby("features", sort=False)):
        ax.bar(x + (i - 0.5) * 0.36, g.pr_auc, 0.34, color=SERIES[i], label=f"Variables {fs}")
    ax.set_xticks(x, [MODELS[m] for m in b.model.unique()]); ax.set_ylabel("PR-AUC (validation)")
    ax.set_ylim(0, 1); ax.legend(fontsize=8); ax.set_title("Modèles de référence (sans traitement du déséquilibre)")
    save(fig, config.FIG_DIR / "base_01_models.png")


if __name__ == "__main__":
    main()
