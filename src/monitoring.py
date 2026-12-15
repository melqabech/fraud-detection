"""Phase 10 — Monitoring expérimental.

On rejoue les périodes validation + test comme un flux de production, fenêtre
par fenêtre (1 h), et on suit :
  * nombre d'alertes / taux d'alerte ;
  * distribution des scores (quantiles) ;
  * data drift : PSI des variables clés et du score vs une référence ;
  * performance quand les labels deviennent disponibles (précision, rappel) ;
  * règles de détection de dégradation.
Un scénario de dérive SIMULÉE est ajouté pour montrer le déclenchement des alarmes.
Produit : dashboard/monitoring_dashboard.html (autonome).
"""
import base64
import io
import json

import joblib
import numpy as np
import pandas as pd

from . import config
from .features import FEATURES
from .plotting import plt, save, SERIES, LEGIT, FRAUD, TEXT2
from .prepare import load_splits

# NB : les variables de volume du flux (tx_count_*) ne sont pas suivies par PSI horaire :
# elles ont une saisonnalité intra-journalière forte (jour/nuit) et une référence
# « même heure de la journée » nécessiterait plusieurs semaines d'historique.
MON_FEATURES = ["V14", "V10", "V4", "V12", "V17", "log_amount"]
PSI_WARN, PSI_ALERT = 0.10, 0.25


def psi(ref, cur, bins=10):
    qs = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(qs) < 3:
        return 0.0
    qs[0], qs[-1] = -np.inf, np.inf
    r = np.histogram(ref, qs)[0] / len(ref)
    c = np.histogram(cur, qs)[0] / max(len(cur), 1)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def simulate_drift(df, start_time, rng):
    """Dérive SIMULÉE (pour démonstration) : à partir de start_time, les montants
    augmentent de 60 % et V14 se décale (changement de population / de mode opératoire)."""
    d = df.copy()
    m = d.Time >= start_time
    d.loc[m, "Amount"] *= 1.6
    d.loc[m, "log_amount"] = np.log1p(d.loc[m, "Amount"])
    d.loc[m, "V14"] = d.loc[m, "V14"] - 0.8 + rng.normal(0, 0.3, m.sum())
    return d


def monitor(stream, model, thr, ref_feat, ref_score):
    stream = stream.copy()
    stream["score"] = model.predict_proba(stream[FEATURES])[:, 1]
    stream["alert"] = (stream.score >= thr).astype(int)
    stream["window"] = (stream.Time // 3600).astype(int)
    ref_alert_rate = (ref_score >= thr).mean()
    rows = []
    for w, g in stream.groupby("window"):
        tp = int(((g.alert == 1) & (g.Class == 1)).sum())
        row = {"heure": w, "n_tx": len(g), "alertes": int(g.alert.sum()), "taux_alerte": g.alert.mean(),
               "fraudes": int(g.Class.sum()), "tp": tp,
               "precision": tp / g.alert.sum() if g.alert.sum() else np.nan,
               "rappel": tp / g.Class.sum() if g.Class.sum() else np.nan,
               "score_p50": g.score.median(), "score_p99": g.score.quantile(0.99),
               "score_p999": g.score.quantile(0.999),
               "psi_score": psi(ref_score, g.score.to_numpy())}
        for f in MON_FEATURES:
            row[f"psi_{f}"] = psi(ref_feat[f].to_numpy(), g[f].to_numpy())
        rows.append(row)
    mon = pd.DataFrame(rows)
    # Règles de dégradation
    sd = np.sqrt(ref_alert_rate * (1 - ref_alert_rate) / mon.n_tx)
    mon["alarme_taux_alerte"] = (np.abs(mon.taux_alerte - ref_alert_rate) > 3 * sd).astype(int)
    psi_cols = [c for c in mon.columns if c.startswith("psi_")]
    mon["psi_max"] = mon[psi_cols].max(axis=1)
    mon["statut_drift"] = np.where(mon.psi_max >= PSI_ALERT, "ALERTE",
                                   np.where(mon.psi_max >= PSI_WARN, "VIGILANCE", "OK"))
    roll_rec = (mon.tp.rolling(3, min_periods=1).sum() / mon.fraudes.rolling(3, min_periods=1).sum())
    mon["rappel_glissant_3h"] = roll_rec
    mon["alarme_performance"] = (roll_rec < 0.6).astype(int)
    return mon, stream, ref_alert_rate


def _fig_to_b64(fig):
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=110, bbox_inches="tight"); plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def plot_monitoring(mon, ref_rate, title):
    figs = {}
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.bar(mon.heure, mon.alertes, color=SERIES[0], width=0.7, label="Alertes")
    ax.plot(mon.heure, mon.n_tx * ref_rate, color=TEXT2, ls="--", lw=1.2, label="Attendu (taux de référence)")
    bad = mon[mon.alarme_taux_alerte == 1]
    ax.scatter(bad.heure, bad.alertes, color=FRAUD, s=50, zorder=3, label="Alarme taux d'alerte (> 3σ)")
    ax.set_xlabel("Heure du flux"); ax.set_ylabel("Alertes / h"); ax.legend(fontsize=8)
    ax.set_title(f"Nombre d'alertes par heure — {title}")
    figs["alerts"] = fig
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(mon.heure, mon.score_p99, color=SERIES[0], label="Score p99")
    ax.plot(mon.heure, mon.score_p999, color=SERIES[6], label="Score p99,9")
    ax.set_yscale("log"); ax.set_xlabel("Heure du flux"); ax.set_ylabel("Score"); ax.legend(fontsize=8)
    ax.set_title("Évolution de la distribution des scores")
    figs["scores"] = fig
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for i, f in enumerate(["psi_score"] + [f"psi_{c}" for c in MON_FEATURES]):
        ax.plot(mon.heure, mon[f], color=SERIES[i % 8], lw=1.5, marker="o", ms=3, label=f.replace("psi_", ""))
    ax.axhline(PSI_WARN, color="#f2a600", ls="--", lw=1); ax.axhline(PSI_ALERT, color="#ec4647", ls="--", lw=1)
    ax.text(mon.heure.min(), PSI_ALERT, " seuil alerte 0,25", color=TEXT2, va="bottom", fontsize=8)
    ax.text(mon.heure.min(), PSI_WARN, " seuil vigilance 0,10", color=TEXT2, va="bottom", fontsize=8)
    ax.set_xlabel("Heure du flux"); ax.set_ylabel("PSI vs référence"); ax.legend(fontsize=8, ncol=4)
    ax.set_title("Data drift (Population Stability Index)")
    figs["psi"] = fig
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(mon.heure, mon.rappel_glissant_3h, color=FRAUD, marker="o", ms=4, label="Rappel glissant 3 h")
    ax.plot(mon.heure, mon.precision, color=SERIES[0], marker="o", ms=4, lw=1.2, label="Précision horaire")
    ax.axhline(0.6, color="#ec4647", ls="--", lw=1)
    ax.set_ylim(0, 1.05); ax.set_xlabel("Heure du flux"); ax.legend(fontsize=8)
    ax.set_title("Performance une fois les labels disponibles (seuil d'alarme rappel < 60 %)")
    figs["perf"] = fig
    return figs


def build_html(sections, kpis):
    css = """body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#f7f7f5;color:#191919}
header{padding:24px 32px;background:#fff;border-bottom:1px solid #e6e6e6}h1{margin:0;font-size:22px}
.sub{color:#666;font-size:13px;margin-top:6px}main{padding:24px 32px;max-width:1150px}
.kpis{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:20px}.kpi{background:#fff;border:1px solid #e6e6e6;border-radius:8px;padding:14px 18px;min-width:150px}
.kpi .v{font-size:24px;font-weight:700}.kpi .l{color:#666;font-size:12px}
section{background:#fff;border:1px solid #e6e6e6;border-radius:8px;padding:16px 20px;margin-bottom:20px}
h2{font-size:16px;margin:0 0 10px}img{max-width:100%}table{border-collapse:collapse;font-size:12px;width:100%}
th,td{padding:4px 8px;border-bottom:1px solid #eee;text-align:right}th{color:#666;font-weight:600}
.ok{color:#008a17;font-weight:600}.warn{color:#b07800;font-weight:600}.bad{color:#c62828;font-weight:600}
.note{background:#fff7e6;border:1px solid #f2d49b;border-radius:8px;padding:10px 14px;font-size:13px;margin-bottom:20px}"""
    k = "".join(f'<div class="kpi"><div class="v">{v}</div><div class="l">{l}</div></div>' for l, v in kpis)
    body = ""
    for title, figs, table in sections:
        imgs = "".join(f'<img src="data:image/png;base64,{_fig_to_b64(f)}" alt="{title}">' for f in figs.values())
        body += f"<section><h2>{title}</h2>{imgs}{table}</section>"
    return f"""<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8"><title>Fraud Detection — Monitoring</title>
<style>{css}</style></head><body><header><h1>Fraud Detection — Dashboard de monitoring (expérimental)</h1>
<div class="sub">Rejeu de la période de test du dataset ULB (référence = période de validation) (septembre 2013, 48 h) comme un flux de production.
Système pédagogique sur données publiques : ce n'est pas un système opérationnel bancaire.</div></header>
<main><div class="kpis">{k}</div>
<div class="note">Les montants de coût sont des hypothèses de simulation. Le scénario « dérive simulée » modifie artificiellement les
données à partir de l'heure 44 pour démontrer le déclenchement des alarmes ; il ne s'agit pas d'une dérive observée.</div>
{body}</main></body></html>"""


def _status_table(mon):
    cols = ["heure", "n_tx", "alertes", "fraudes", "tp", "precision", "rappel_glissant_3h", "psi_score", "psi_max", "statut_drift"]
    t = mon[cols].copy()
    for c in ["precision", "rappel_glissant_3h", "psi_score", "psi_max"]:
        t[c] = t[c].map(lambda v: "—" if pd.isna(v) else f"{v:.2f}")
    cls = {"OK": "ok", "VIGILANCE": "warn", "ALERTE": "bad"}
    t["statut_drift"] = t["statut_drift"].map(lambda s: f'<span class="{cls[s]}">{s}</span>')
    return t.to_html(index=False, escape=False, border=0)


def main():
    s = load_splits()
    art = joblib.load(config.MODELS_DIR / "fraud_model.joblib")
    model, thr = art["model"], art["thresholds"]["cout_minimal_robuste"]
    # Référence = période de validation (fenêtre juste avant la "mise en production").
    # Une référence = train (qui contient la nuit) produirait un faux drift dû à la
    # saisonnalité intra-journalière (ex. V12 : PSI ~0,27 vs train, à toute heure).
    ref_feat = s["valid"]
    ref_score = model.predict_proba(s["valid"][FEATURES])[:, 1]
    stream = s["test"]
    mon, scored, ref_rate = monitor(stream, model, thr, ref_feat, ref_score)
    mon.to_csv(config.TABLES_DIR / "monitoring_hourly.csv", index=False)

    rng = np.random.default_rng(0)
    drifted = simulate_drift(stream, 44 * 3600, rng)
    mon_d, _, _ = monitor(drifted, model, thr, ref_feat, ref_score)
    mon_d.to_csv(config.TABLES_DIR / "monitoring_hourly_simulated_drift.csv", index=False)

    figs = plot_monitoring(mon, ref_rate, "flux réel (période de test)")
    for k, f in figs.items():
        f.savefig(config.FIG_DIR / f"mon_{k}.png", bbox_inches="tight", dpi=110)
    figs_d = plot_monitoring(mon_d, ref_rate, "dérive SIMULÉE à partir de l'heure 44")
    figs_d["psi"].savefig(config.FIG_DIR / "mon_psi_simulated_drift.png", bbox_inches="tight", dpi=110)
    te_scored = scored[scored.Time >= s["test"].Time.min()]
    tp = int(((te_scored.alert == 1) & (te_scored.Class == 1)).sum())
    kpis = [("Transactions rejouées", f"{len(scored):,}".replace(",", " ")),
            ("Alertes générées", f"{int(scored.alert.sum())}"),
            ("Taux d'alerte", f"{scored.alert.mean():.3%}"),
            ("Fraudes détectées", f"{tp} / {int(te_scored.Class.sum())}"),
            ("Précision des alertes", f"{tp / max(te_scored.alert.sum(), 1):.0%}"),
            ("Fenêtres en alerte drift (réel)", f"{int((mon.statut_drift == 'ALERTE').sum())} / {len(mon)}")]
    html = build_html([("1. Flux réel (période de test, heures 40-48) — alertes, scores, drift, performance", figs, _status_table(mon)),
                       ("2. Scénario de dérive SIMULÉE (démonstration des alarmes)", figs_d, _status_table(mon_d))], kpis)
    (config.DASHBOARD_DIR / "monitoring_dashboard.html").write_text(html, encoding="utf-8")
    print(mon[["heure", "n_tx", "alertes", "fraudes", "tp", "psi_max", "statut_drift", "alarme_taux_alerte"]].to_string())
    print(mon_d[["heure", "psi_max", "statut_drift", "alarme_taux_alerte", "alarme_performance"]].to_string())


if __name__ == "__main__":
    main()
