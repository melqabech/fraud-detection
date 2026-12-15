"""Phases 7-9 : choix du modèle final, optimisation du seuil (sur VALIDATION),
évaluation finale sur TEST, analyse d'erreurs, comparaison supervisé / anomalies,
explicabilité SHAP."""
import json

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import precision_recall_curve, average_precision_score

from . import config
from .evaluate import fraud_loss, ranking_metrics, threshold_metrics, cost_curve, bootstrap_ci, recall_at_fpr
from .features import FEATURES
from .plotting import plt, save, SERIES, LEGIT, FRAUD, TEXT2
from .prepare import load_splits

F, T = config.FIG_DIR, config.TABLES_DIR


def choose_thresholds(y, s, amount, n_boot=200, seed=0):
    """Toutes les règles sont calculées sur la validation uniquement.
    Avec seulement 57 fraudes en validation, le minimum de la courbe de coût est
    instable : on retient la MÉDIANE des seuils optimaux sur des rééchantillons
    bootstrap de la validation (seuil « coût minimal robuste »)."""
    y, s, amount = map(np.asarray, (y, s, amount))
    grid = np.unique(np.quantile(s, np.linspace(0.90, 0.99999, 400)))
    cc = cost_curve(y, s, amount, grid)
    t_cost = float(cc.loc[cc.total_cost.idxmin(), "threshold"])
    rng = np.random.default_rng(seed)
    boot = []
    loss = fraud_loss(amount)
    fp_unit = config.COST_INVESTIGATION + config.COST_FP_FRICTION
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        yi, si, li = y[i], s[i], loss[i]
        above = si[None, :] >= grid[:, None]                      # (seuils, transactions)
        fn_cost = ((~above) & (yi == 1)) @ li
        tp_cost = config.COST_INVESTIGATION * (above & (yi == 1)).sum(1)
        fp_cost = fp_unit * (above & (yi == 0)).sum(1)
        boot.append(grid[np.argmin(fn_cost + tp_cost + fp_cost)])
    t_robust = float(np.median(boot))
    p, r, th = precision_recall_curve(y, s)
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    t_f1 = float(th[np.argmax(f1[:-1])])
    # palier "blocage" : plus petit seuil donnant une précision >= 97 % en validation
    ok = np.where(p[:-1] >= 0.97)[0]
    t_block = float(th[ok[0]]) if len(ok) else float(th[-1])
    # budget d'alertes : 0,1 % des transactions (capacité d'analyse supposée)
    t_budget = float(np.quantile(s, 1 - 0.001))
    return cc, {"cout_minimal_robuste": t_robust, "cout_minimal_brut": t_cost, "f1_max": t_f1,
                "budget_0.1%": t_budget, "blocage_precision97": max(t_block, t_robust)}, boot


def main(final_key=None):
    s = load_splits()
    cands = joblib.load(config.MODELS_DIR / "tuned_candidates.joblib")
    tun = pd.read_csv(T / "tuning_results.csv")
    tun["key"] = tun.model + "__" + tun.strategy
    # Sélection : meilleure PR-AUC moyenne en CV temporelle (plus stable que la validation à 57 fraudes)
    final_key = final_key or tun.sort_values("cv_pr_auc_best").iloc[-1].key
    model = cands[final_key]
    print("modèle final :", final_key)

    va, te = s["valid"], s["test"]
    yva, yte = va.Class.to_numpy(), te.Class.to_numpy()
    sva = model.predict_proba(va[FEATURES])[:, 1]
    ste = model.predict_proba(te[FEATURES])[:, 1]

    # ---------------- Seuils (validation)
    cc, thr, boot = choose_thresholds(yva, sva, va.Amount.to_numpy())
    pd.Series(boot, name="threshold").to_csv(T / "threshold_bootstrap_valid.csv", index=False)
    cc.to_csv(T / "cost_curve_valid.csv", index=False)
    pol_rows = []
    for name, t in thr.items():
        pol_rows.append({"regle": name, "split": "validation", **threshold_metrics(yva, sva, t, va.Amount)})
        pol_rows.append({"regle": name, "split": "test", **threshold_metrics(yte, ste, t, te.Amount)})
    pol_rows.append({"regle": "0.5 (par défaut)", "split": "test", **threshold_metrics(yte, ste, 0.5, te.Amount)})
    pol = pd.DataFrame(pol_rows)
    pol.to_csv(T / "threshold_policies.csv", index=False)
    print(pol[["regle", "split", "threshold", "alerts", "tp", "fp", "fn", "precision", "recall", "total_cost", "saving_vs_no_model"]].to_string())

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    sel = cc[cc.alerts <= 1000]
    chosen = threshold_metrics(yva, sva, thr["cout_minimal_robuste"])["alerts"]
    axes[0].plot(sel.alerts, sel.total_cost, color=SERIES[0], label="Coût total simulé")
    axes[0].plot(sel.alerts, sel.cost_fn, color=FRAUD, lw=1.4, label="Fraudes manquées")
    axes[0].plot(sel.alerts, sel.cost_alerts, color=SERIES[2], lw=1.4, label="Traitement des alertes")
    axes[0].axvline(chosen, color=TEXT2, ls="--", lw=1)
    axes[0].text(chosen, axes[0].get_ylim()[1] * 0.55, f" seuil retenu\n ({chosen} alertes)", color=TEXT2, fontsize=8, va="top")
    axes[0].set_xscale("log"); axes[0].set_xlabel("Nombre d'alertes générées (validation, ~7 h)")
    axes[0].set_ylabel("€ (hypothèses de simulation)")
    axes[0].set_title("Coût simulé selon le nombre d'alertes"); axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
    axes[1].plot(sel.alerts, sel.precision, color=SERIES[0], label="Précision")
    axes[1].plot(sel.alerts, sel.recall, color=FRAUD, label="Rappel")
    axes[1].axvline(chosen, color=TEXT2, ls="--", lw=1)
    axes[1].set_xscale("log"); axes[1].set_xlabel("Nombre d'alertes générées (validation)")
    axes[1].set_title("Précision / rappel selon le nombre d'alertes"); axes[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    save(fig, F / "thr_01_cost_curve_valid.png")

    # ---------------- Évaluation finale (test) : supervisés + anomalies + hybride
    an = joblib.load(config.PROCESSED_DIR / "anomaly_scores.joblib")
    scores_te = {"Modèle final (" + final_key + ")": ste}
    for k, m in cands.items():
        if k != final_key:
            scores_te[k] = m.predict_proba(te[FEATURES])[:, 1]
    for k, v in an["test"].items():
        scores_te["[non supervisé] " + k] = v
    # Hybride : moyenne pondérée des rangs (score supervisé, meilleur détecteur d'anomalies
    # en validation) — détecteur ET pondération choisis sur la validation
    from scipy.stats import rankdata
    best_an = max(an["valid"], key=lambda k: average_precision_score(yva, an["valid"][k]))
    best_w, best_ap = 1.0, -1
    for w in np.linspace(0, 1, 11):
        h = w * rankdata(sva) + (1 - w) * rankdata(an["valid"][best_an])
        ap = average_precision_score(yva, h)
        if ap > best_ap:
            best_w, best_ap = w, ap
    scores_te[f"[hybride] final + {best_an} (w={best_w:.1f})"] = (
        best_w * rankdata(ste) + (1 - best_w) * rankdata(an["test"][best_an]))

    bench = []
    for k, sc in scores_te.items():
        lo, hi = bootstrap_ci(yte, sc, n=300)
        bench.append({"modele": k, **ranking_metrics(yte, sc), "pr_auc_ci95": f"[{lo:.3f} ; {hi:.3f}]"})
    bench = pd.DataFrame(bench).sort_values("pr_auc", ascending=False)
    bench.to_csv(T / "final_benchmark_test.csv", index=False)
    print(bench.to_string())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    sup = [k for k in scores_te if not k.startswith("[")][:3]
    uns = [k for k in scores_te if k.startswith("[non")]
    for ax, keys, ttl in [(axes[0], sup, "Modèles supervisés"), (axes[1], [sup[0]] + uns, "Supervisé vs détection d'anomalies")]:
        for i, k in enumerate(keys):
            p, r, _ = precision_recall_curve(yte, scores_te[k])
            ax.plot(r, p, color=SERIES[i if ax is axes[0] else (0 if i == 0 else i + 2)], lw=2.2 if i == 0 else 1.4,
                    label=f"{k.replace('[non supervisé] ', '')} — PR-AUC {average_precision_score(yte, scores_te[k]):.2f}")
        ax.axhline(yte.mean(), color=TEXT2, ls=":", lw=1)
        ax.set_xlabel("Rappel"); ax.set_title(ttl + " — test (75 fraudes)"); ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    axes[0].set_ylabel("Précision")
    save(fig, F / "eval_01_pr_curves_test.png")

    # matrice de confusion (règle coût minimal)
    m = threshold_metrics(yte, ste, thr["cout_minimal_robuste"])
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    ax.imshow(cm, cmap="Blues", norm=plt.matplotlib.colors.LogNorm())
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}".replace(",", " "), ha="center", va="center", color="#191919", fontsize=12, fontweight="bold")
    ax.set_xticks([0, 1], ["Pas d'alerte", "Alerte"]); ax.set_yticks([0, 1], ["Légitime", "Fraude"])
    ax.grid(False); ax.set_title("Matrice de confusion — test\n(seuil coût minimal choisi en validation)")
    save(fig, F / "eval_02_confusion_test.png")

    # ---------------- Analyse d'erreurs (test)
    te = te.copy(); te["score"] = ste; te["alert"] = (ste >= thr["cout_minimal_robuste"]).astype(int)
    te["outcome"] = np.select([(te.Class == 1) & (te.alert == 1), (te.Class == 1) & (te.alert == 0),
                               (te.Class == 0) & (te.alert == 1)], ["TP", "FN", "FP"], "TN")
    err = te.groupby("outcome").agg(n=("Amount", "size"), montant_median=("Amount", "median"),
                                    montant_total=("Amount", "sum"), score_median=("score", "median"),
                                    part_nuit=("is_night", "mean"))
    err.to_csv(T / "error_analysis_test.csv")
    te[te.outcome.isin(["FN", "FP"])][["Time", "Amount", "score", "outcome", "V14", "V10", "V4", "V12"]] \
        .sort_values("outcome").to_csv(T / "errors_detail_test.csv", index=False)
    print(err)

    # ---------------- SHAP
    est = model.named_steps["model"]
    pre = model[:-1] if len(model.steps) > 1 else None
    Xs = te[FEATURES]
    Xexp = pd.DataFrame(pre.transform(Xs), columns=FEATURES, index=Xs.index) if pre is not None and hasattr(pre, "transform") else Xs
    rng = np.random.default_rng(0)
    fp_idx = np.where(te.outcome.to_numpy() == "FP")[0]
    idx = np.unique(np.concatenate([np.where(yte == 1)[0], fp_idx, rng.choice(np.where(yte == 0)[0], 3000, replace=False)]))
    sub = Xexp.iloc[idx]
    explainer = shap.TreeExplainer(est)
    sv = explainer(sub)
    if sv.values.ndim == 3:
        sv = sv[:, :, 1]
    joblib.dump(explainer, config.MODELS_DIR / "shap_explainer.joblib")
    plt.figure(); shap.summary_plot(sv, sub, show=False, max_display=15)
    plt.title("SHAP — impact des variables (test, fraudes + 3 000 légitimes)", fontsize=11)
    save(plt.gcf(), F / "shap_01_summary.png")
    plt.figure(); shap.plots.bar(sv, max_display=15, show=False)
    save(plt.gcf(), F / "shap_02_bar.png")
    top1 = pd.Series(np.abs(sv.values).mean(0), index=FEATURES).sort_values(ascending=False)
    plt.figure(); shap.plots.scatter(sv[:, top1.index[0]], color=sv[:, top1.index[1]], show=False)
    save(plt.gcf(), F / "shap_03_dependence.png")
    sub_out = te.iloc[idx].outcome.to_numpy()
    for lab in ["TP", "FP", "FN"]:
        pos = np.where(sub_out == lab)[0]
        if len(pos):
            j = pos[np.argmax(te.iloc[idx].score.to_numpy()[pos])] if lab != "FN" else pos[0]
            plt.figure(); shap.plots.waterfall(sv[j], max_display=10, show=False)
            plt.title(f"Explication d'une transaction {lab} (score={te.iloc[idx].score.iloc[j]:.3f})", fontsize=10)
            save(plt.gcf(), F / f"shap_04_waterfall_{lab}.png")

    # Comparaison des variables entre modèles
    comp = {"SHAP " + final_key: top1}
    for k, m2 in cands.items():
        if k == final_key:
            continue
        e2 = m2.named_steps["model"]
        if hasattr(e2, "coef_"):
            comp["|coef| standardisé " + k] = pd.Series(np.abs(e2.coef_[0]), index=FEATURES)
        else:
            ex2 = shap.TreeExplainer(e2)
            v2 = ex2(Xs.iloc[idx])
            v2 = v2.values if v2.values.ndim == 2 else v2.values[:, :, 1]
            comp["SHAP " + k] = pd.Series(np.abs(v2).mean(0), index=FEATURES)
    ranks = pd.DataFrame({k: v.rank(ascending=False).astype(int) for k, v in comp.items()}).sort_values("SHAP " + final_key)
    ranks.head(15).to_csv(T / "feature_rank_comparison.csv")
    print(ranks.head(12))

    joblib.dump({"model": model, "model_key": final_key, "features": FEATURES, "thresholds": thr,
                 "hybrid_weight": best_w}, config.MODELS_DIR / "fraud_model.joblib")
    json.dump({"model_key": final_key, "thresholds": thr}, open(config.MODELS_DIR / "model_card.json", "w"), indent=2)
    te[["Time", "Amount", "Class", "score", "alert"]].to_csv(config.PROCESSED_DIR / "test_scored.csv", index=False)


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else None)
