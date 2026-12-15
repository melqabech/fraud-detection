# Fraud Detection System — détection de fraude sur transactions par carte

Projet portfolio (Risk Analytics / Data Science bancaire). Système **expérimental** qui attribue un score de risque à
chaque transaction, décide d'une alerte selon une règle optimisée sur les coûts, explique ses décisions (SHAP) et
surveille sa propre stabilité. Il repose sur des données publiques et **n'est pas présenté comme un système opérationnel**.

📄 Rapport complet : [`reports/RAPPORT.md`](reports/RAPPORT.md) · 📊 Dashboard : [`dashboard/monitoring_dashboard.html`](dashboard/monitoring_dashboard.html)

## Contexte métier
Les fraudes sont rares, évoluent dans le temps et chaque fausse alerte a un coût (investigation, gêne client).
L'objectif n'est pas seulement de classer, mais de **décider quand déclencher une alerte** sous contrainte de capacité.

## Données
[Credit Card Fraud Detection — ULB / Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) : 284 807 transactions
de septembre 2013 (48 h), 492 fraudes (0,173 %). `V1`–`V28` sont des composantes ACP anonymisées.
**Limites** : 2 jours seulement, pas d'identifiant client, variables non interprétables → pas de variables comportementales.

## Méthodologie
1. **Validation chronologique** : train (0–33 h) / validation (33–40 h) / test (40–48 h) ; CV `TimeSeriesSplit` dans le train.
2. **Feature engineering** sans fuite : heure cyclique, micro-montants, contexte du flux sur le passé (10 min).
3. **Benchmark** : régression logistique, Random Forest, XGBoost, LightGBM.
4. **Déséquilibre** : pondération, sous/sur-échantillonnage, SMOTE, Borderline-SMOTE, focal loss — rééchantillonnage
   **uniquement dans les folds d'entraînement** (pipelines imblearn).
5. **Optimisation** des hyperparamètres (RandomizedSearchCV, PR-AUC, CV temporelle).
6. **Détection d'anomalies** : Isolation Forest, LOF, One-Class SVM, autoencodeur + hybride.
7. **Seuil** choisi sur la validation selon une matrice de coût **hypothétique** explicite ; règle à deux paliers (alerte / blocage).
8. **SHAP** : importance globale, dépendance, explications individuelles (TP / FP / FN), comparaison entre modèles.
9. **Évaluation finale** unique sur le test avec intervalles de confiance bootstrap.
10. **Monitoring** : alertes/heure, distribution des scores, PSI, performance glissante, scénario de dérive simulée.

## Résultats (test, 75 fraudes)
| Modèle | PR-AUC [IC 95 %] | ROC-AUC | Rappel @ FPR 0,1 % |
|---|---|---|---|
| **XGBoost pondéré (retenu)** | **0,80** [0,72 ; 0,89] | 0,974 | 0,79 |
| LightGBM sous-échantillonné | 0,80 [0,72 ; 0,88] | 0,987 | 0,80 |
| Régression logistique pondérée | 0,68 [0,57 ; 0,81] | 0,983 | 0,77 |
| LOF (meilleur non supervisé) | 0,31 [0,22 ; 0,44] | 0,918 | 0,57 |

Règle d'alerte retenue (seuil fixé sur la validation) : **56 alertes sur ~57 000 transactions, 53 fraudes détectées,
3 fausses alertes** (précision 95 %, rappel 71 %). Coût simulé −52 % vs absence de modèle (hypothèses dans le rapport).

**Conclusions clés** : le traitement du déséquilibre aide fortement la régression logistique mais peu les modèles d'arbres ;
SMOTE n'est pas une solution universelle ; LightGBM avec forte pondération diverge ; la ROC-AUC (> 0,9 pour tous les
détecteurs d'anomalies) masque des PR-AUC très faibles ; le choix du seuil a plus d'impact opérationnel que le choix de l'algorithme.

## Structure
```
fraud_detection/
├── data/raw/                  # creditcard.csv (non versionné)
├── data/processed/            # splits et scores générés
├── notebooks/                 # notebook de démonstration exécuté
├── src/
│   ├── config.py              # chemins, hypothèses de coût
│   ├── data_processing.py     # chargement, qualité, split chronologique
│   ├── features.py            # feature engineering sans fuite + dictionnaire
│   ├── eda.py                 # analyse exploratoire
│   ├── prepare.py             # jeu enrichi + splits
│   ├── modeling.py            # modèles, stratégies de déséquilibre, focal loss
│   ├── train.py               # baseline, étude du déséquilibre, tuning
│   ├── anomaly.py             # Isolation Forest, LOF, OCSVM, autoencodeur
│   ├── evaluate.py            # métriques, coûts, bootstrap
│   ├── final.py               # seuils, évaluation test, erreurs, SHAP
│   ├── monitoring.py          # PSI, alertes, dashboard HTML
│   ├── predict.py             # FraudScorer : transaction -> score -> décision -> explication
│   └── api.py                 # API FastAPI expérimentale
├── models/                    # modèle final, explainer SHAP, model card
├── reports/                   # RAPPORT.md, figures/, tables/
├── dashboard/                 # monitoring_dashboard.html
└── tests/                     # tests (fuite temporelle, cohérence online/batch, coûts)
```

## Reproduire
```bash
pip install -r requirements.txt
# placer creditcard.csv dans data/raw/
bash run_all.sh            # ~25 min sur 4 cœurs
pytest -q tests
python -m src.predict      # exemple de scoring d'une transaction
uvicorn src.api:app        # API : POST /score
```
