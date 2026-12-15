# Fraud Detection System — Rapport d'étude

> **Projet portfolio expérimental** construit sur un jeu de données public (ULB / Kaggle, septembre 2013).
> Ce n'est pas un système opérationnel bancaire. Tous les montants de coût sont des **hypothèses de simulation**.

## Résumé

| Élément | Résultat |
|---|---|
| Données | 284 807 transactions sur 48 h, 492 fraudes (0,173 %) |
| Validation | Découpage **chronologique** : train 0–33,4 h, validation 33,4–40,3 h, test 40,3–48 h |
| Modèle retenu | XGBoost avec pondération de classe (`scale_pos_weight` ≈ 204), optimisé par CV temporelle |
| PR-AUC test | **0,80** (IC 95 % bootstrap : 0,72 – 0,89), ROC-AUC 0,97 |
| Rappel à 0,1 % de faux positifs (test) | 79 % |
| Règle d'alerte (choisie sur validation) | seuil 0,973 → sur le test : **56 alertes, 53 fraudes, 3 fausses alertes** (précision 95 %, rappel 71 %) |
| Coût simulé (test) | 4 252 € contre 8 803 € sans modèle (−52 %, hypothèses explicites ci-dessous) |
| Non supervisé | Meilleur détecteur d'anomalies : LOF, PR-AUC 0,31 — nettement sous le supervisé |

Le message principal : **sur ce dataset, la qualité de la validation temporelle, la gestion du déséquilibre et le choix du
seuil comptent davantage que le choix de l'algorithme** — les meilleurs modèles à base d'arbres sont statistiquement
indiscernables (intervalles de confiance qui se recouvrent largement), tandis que le seuil change le nombre d'alertes d'un facteur 2.

---

## 1. Formulation du problème (Phase 1)

**Objectif.** Attribuer à chaque transaction un score `Score(x_i) = P(Fraude_i = 1 | X_i)` puis décider :
`ACCEPTER`, `ALERTE_INVESTIGATION` (revue par un analyste) ou `BLOQUER_ET_CONTACTER_CLIENT`.

**Type de système.** Approche **supervisée principale** (labels disponibles), comparée à une approche
**non supervisée / semi-supervisée** (détection d'anomalies) et à un **hybride** (combinaison des rangs).

**Contraintes métier prises en compte.**
- Fraudes rares (1 pour ~578) → métriques orientées classe positive : PR-AUC, rappel à FPR fixé, Precision@K.
- Capacité d'investigation limitée → nombre d'alertes suivi explicitement.
- Comportements qui évoluent → validation chronologique, monitoring du drift.
- Le score doit être explicable pour l'analyste → SHAP par transaction.

**Information disponible au moment de la décision.** Toutes les variables sont calculées uniquement à partir
de la transaction courante et des transactions **passées** du flux (testé automatiquement, `tests/test_pipeline.py`).

## 2. Exploration des données (Phase 2)

Contrôle qualité : 0 valeur manquante, 1 081 lignes dupliquées (conservées : en production on ne pourrait pas les
supprimer avant scoring ; elles contiennent 32 fraudes), 1 825 montants nuls. Les composantes V1–V28 sont
décorrélées entre elles (corrélation max ≈ 0 : c'est une ACP).

![Déséquilibre](figures/eda_01_class_imbalance.png)

**Montants.** Les fraudes ont une médiane de 9,25 € contre 22 € pour les légitimes, mais une moyenne plus élevée
(122 € vs 88 €) : distribution bimodale. Le taux de fraude est **8,6× la moyenne pour les montants nuls** et 3× pour
les montants ≤ 1 € — pattern classique de « test de carte » avant une fraude plus importante.

![Montants](figures/eda_02_amount.png)

**Temps.** Le volume suit un cycle jour/nuit marqué ; le taux de fraude culmine dans les heures creuses (nuit),
quand le volume légitime baisse (jusqu'à 1,7 % de fraudes entre 2 h et 3 h, contre 0,17 % en moyenne).

![Temps](figures/eda_03_time.png)

**Variables PCA.** V14, V10, V12, V4, V11 et V17 séparent le mieux les classes (KS > 0,7).

![KS](figures/eda_04_ks_features.png)
![Top features](figures/eda_05_top_features.png)

## 3. Feature engineering (Phase 3)

Le dataset n'a **pas d'identifiant client** : les variables comportementales recommandées (écart au montant habituel,
fréquence par carte, temps depuis la dernière opération du client…) sont **impossibles à construire honnêtement**.
Variables créées (toutes disponibles au moment de la transaction) :

| Variable | Description |
|---|---|
| `hour_sin`, `hour_cos` | Heure du jour encodée de façon cyclique |
| `is_night` | Transaction entre 0 h et 6 h |
| `log_amount` | log(1 + montant) |
| `amount_is_zero`, `amount_le_1` | Micro-transactions (tests de carte) |
| `tx_count_60s`, `tx_count_10min` | Charge du flux global sur les 60 s / 10 min **précédentes** |
| `secs_since_prev` | Secondes depuis la transaction précédente du flux |
| `amount_vs_rolling_mean` | Montant / moyenne des montants des 10 min précédentes |

La variable brute `Time` est exclue (elle encode la position dans les 48 h et ne généraliserait pas).

**Résultat honnête :** l'apport des variables enrichies est faible sur XGBoost (PR-AUC validation 0,784 dans les deux cas),
car les composantes PCA concentrent l'information. Elles restent dans le modèle : `log_amount` et `amount_vs_rolling_mean`
figurent dans le top 15 SHAP. Dans une extension avec historique client, c'est ici que se trouverait le gain principal.

![Baseline](figures/base_01_models.png)

## 4. Validation

- **Découpage chronologique** 60 / 20 / 20 sur le temps (aucune seconde partagée entre splits).

| Split | Période (h) | Transactions | Fraudes | Taux |
|---|---|---|---|---|
| train | 0,0 – 33,4 | 170 882 | 360 | 0,211 % |
| validation | 33,4 – 40,3 | 56 963 | 57 | 0,100 % |
| test | 40,3 – 48,0 | 56 962 | 75 | 0,132 % |

- **Sélection de modèle et hyperparamètres** : `TimeSeriesSplit` (4 folds à fenêtre croissante) **dans le train**.
- **Choix du seuil** : sur la validation uniquement. **Le test n'est utilisé qu'une fois**, pour l'évaluation finale.
- **Rééchantillonnage** (SMOTE, etc.) placé **dans un pipeline imblearn** : appliqué seulement aux données d'entraînement de chaque fold.
- Limite : 57 fraudes en validation et 75 en test → incertitude importante (intervalles bootstrap fournis) ;
  48 heures ne permettent **pas** de démontrer une généralisation à long terme.

## 5. Modèles de référence et gestion du déséquilibre (Phases 4–5)

Quatre familles (régression logistique, Random Forest, XGBoost, LightGBM) × stratégies : aucune, pondération de classe,
sous-échantillonnage aléatoire, sur-échantillonnage aléatoire, SMOTE, Borderline-SMOTE (ratio cible 1:10),
et **focal loss** (implémentation personnalisée pour XGBoost, γ = 2, α = 0,25) en extension.

![Déséquilibre](figures/imb_01_strategies.png)

Enseignements :
1. **La régression logistique profite nettement du traitement du déséquilibre** (PR-AUC CV 0,66 → 0,75–0,76).
2. **XGBoost est robuste** : toutes les stratégies donnent 0,78–0,81 en CV ; les différences sont inférieures à l'écart-type entre folds (≈ 0,06).
3. **SMOTE n'apporte rien** aux modèles d'arbres ici — il n'est pas une solution universelle.
4. **LightGBM avec pondération forte diverge** (PR-AUC 0,01 en validation) : `scale_pos_weight` ≈ 470 combiné à des feuilles
   de 31 nœuds provoque un sur-apprentissage sévère des quelques fraudes. Démonstration utile qu'une technique de
   déséquilibre doit être validée, pas appliquée par défaut.
5. Le sous-échantillonnage est **4 à 40× plus rapide** pour une performance proche — argument pertinent pour un réentraînement fréquent.

**Optimisation des hyperparamètres** (RandomizedSearchCV, 25 itérations, CV temporelle, métrique PR-AUC) :

| Modèle | Stratégie | PR-AUC CV | PR-AUC validation |
|---|---|---|---|
| **XGBoost** | pondération (`scale_pos_weight` optimisé : 204) | **0,814** | **0,794** |
| LightGBM | sous-échantillonnage | 0,794 | 0,760 |
| Régression logistique | pondération (C optimisé) | 0,729 | 0,670 |

Le modèle final est choisi sur la **PR-AUC en CV temporelle** (plus stable que la validation à 57 fraudes) : XGBoost pondéré
(`max_depth=3`, 689 arbres, `learning_rate≈0,089`, régularisations L1/L2 faibles).

## 6. Détection d'anomalies (Phase 6)

Entraînement sans labels de fraude : Isolation Forest sur tout le train (non supervisé), LOF, One-Class SVM et
autoencodeur (MLP 38→24→12→24→38) sur des transactions légitimes (semi-supervisé). Hyperparamètres choisis sur la validation.

| Détecteur | PR-AUC test | ROC-AUC test |
|---|---|---|
| LOF (k = 20) | 0,31 | 0,92 |
| Autoencodeur | 0,21 | 0,93 |
| One-Class SVM | 0,07 | 0,93 |
| Isolation Forest | 0,06 | 0,96 |
| *XGBoost supervisé (rappel)* | *0,80* | *0,97* |

- Les ROC-AUC élevées (> 0,9) **masquent** des PR-AUC très faibles : illustration directe de pourquoi la ROC-AUC
  est trompeuse en déséquilibre extrême.
- **Hybride** : la pondération optimale (sur validation) entre XGBoost et LOF vaut 1,0 → le détecteur d'anomalies
  n'apporte pas d'information complémentaire ici. Son intérêt réel serait la détection de **nouveaux schémas de fraude**
  absents des labels, que ce dataset de 48 h ne permet pas d'évaluer.

![PR curves](figures/eval_01_pr_curves_test.png)

## 7. Optimisation du seuil d'alerte (Phase 7)

**Matrice de coût — hypothèses de simulation (pas des montants réels)** :

| Issue | Coût supposé |
|---|---|
| Fraude manquée (FN) | max(montant de la transaction, 25 €) — perte + frais de traitement/chargeback |
| Alerte (TP ou FP) | 5 € d'investigation |
| Fausse alerte (FP) | + 10 € de friction client (appel, blocage, risque d'attrition) |

Règles comparées, **toutes calculées sur la validation** :

| Règle | Seuil | Validation : alertes / TP / FP | Test : alertes / TP / FP / FN | Précision test | Rappel test | Coût test |
|---|---|---|---|---|---|---|
| **Coût minimal (retenue)** | 0,973 | 44 / 42 / 2 | 56 / 53 / 3 / 22 | 95 % | 71 % | 4 252 € |
| F1 max | 0,978 | 44 / 42 / 2 | 55 / 53 / 2 / 22 | 96 % | 71 % | 4 237 € |
| Budget 0,1 % des transactions | 0,759 | 57 / 44 / 13 | 70 / 58 / 12 / 17 | 83 % | 77 % | 3 301 € |
| Palier blocage (précision ≥ 97 %) | 0,993 | 42 / 41 / 1 | 52 / 51 / 1 / 24 | 98 % | 68 % | 4 283 € |
| 0,5 par défaut (référence) | 0,5 | — | 77 / 58 / 19 / 17 | 75 % | 77 % | 3 406 € |

Coût sans modèle sur le test : 8 803 €.

![Coût](figures/thr_01_cost_curve_valid.png)

**Stratégie de déclenchement proposée** (deux paliers) :
- score ≥ 0,993 → **blocage + contact client** (précision ≥ 97 % en validation) ;
- 0,973 ≤ score < 0,993 → **alerte pour investigation** ;
- sinon → acceptée.

**Lecture critique.** La courbe de coût en validation est **plate** entre ~45 et ~60 alertes (écart < 130 €, inférieur au
bruit d'échantillonnage avec 57 fraudes). A posteriori, la règle « budget 0,1 % » aurait été moins coûteuse sur le test —
mais la choisir en regardant le test serait une fuite. La recommandation honnête est de **réestimer le seuil sur une
période de validation plus longue** et de choisir, à coût équivalent, le seuil le plus bas compatible avec la capacité
d'investigation (plus de rappel). La stabilité a été vérifiée par bootstrap de la validation (200 rééchantillons, seuil médian identique).

![Confusion](figures/eval_02_confusion_test.png)

## 8. Explicabilité (Phase 8)

![SHAP summary](figures/shap_01_summary.png)

- Variables dominantes : **V4, V14, V12, V11, V1, V10** — cohérent avec l'analyse KS univariée.
- Les composantes PCA **n'ont pas d'interprétation métier** : SHAP dit *quelle* composante pèse, pas *quel comportement*.
  Avec des données réelles, on expliquerait par « montant 8× supérieur à l'habitude », « nouveau pays », etc.
- **Comparaison entre modèles** (rang d'importance) : le trio V4 / V14 / V12 est en tête pour XGBoost, LightGBM et la
  régression logistique ; les modèles d'arbres exploitent en plus V11, V1, V7 (effets non linéaires), que la logistique classe 20e–35e.

| Variable | SHAP XGBoost | SHAP LightGBM | \|coef\| logistique |
|---|---|---|---|
| V4 | 1 | 2 | 1 |
| V14 | 2 | 1 | 2 |
| V12 | 3 | 3 | 3 |
| V11 | 4 | 9 | 20 |
| V1 | 5 | 21 | 21 |
| V10 | 6 | 4 | 9 |
| amount_vs_rolling_mean | 13 | 11 | 4 |

Explications individuelles (waterfall) : vraie fraude détectée, fausse alerte, fraude manquée.

![TP](figures/shap_04_waterfall_TP.png)
![FP](figures/shap_04_waterfall_FP.png)
![FN](figures/shap_04_waterfall_FN.png)

La fausse alerte ressemble à une fraude typique (V14 très négatif, V4 élevé) : sans historique client, rien ne permet
de la distinguer. La fraude manquée illustrée (score 0,48, juste sous le seuil) présente bien le signal V14/V4, mais il est
compensé par plusieurs composantes « normales » (V1, V16, V7, V10) : c'est un cas limite. La majorité des fraudes manquées
ont en revanche un score quasi nul (section 9).

## 9. Évaluation finale et analyse d'erreurs (Phase 9)

| Modèle (test) | PR-AUC [IC 95 %] | ROC-AUC | Rappel @ FPR 0,1 % | Rappel @ FPR 1 % | Precision@50 |
|---|---|---|---|---|---|
| **XGBoost pondéré (final)** | **0,80** [0,72 ; 0,89] | 0,974 | 0,79 | 0,87 | 0,98 |
| LightGBM sous-échantillonné | 0,80 [0,72 ; 0,88] | 0,987 | 0,80 | 0,85 | 0,98 |
| Régression logistique pondérée | 0,68 [0,57 ; 0,81] | 0,983 | 0,77 | 0,87 | 0,78 |
| LOF (non supervisé) | 0,31 [0,22 ; 0,44] | 0,918 | 0,57 | 0,80 | 0,52 |

La PR-AUC test (0,80) est cohérente avec la CV (0,81) et la validation (0,79) : **pas de sur-apprentissage du processus de sélection**.

**Analyse d'erreurs (test, seuil retenu)** :

| Issue | n | Montant médian | Montant total | Score médian |
|---|---|---|---|---|
| Fraudes détectées (TP) | 53 | 1,59 € | 4 049 € | 0,99995 |
| Fraudes manquées (FN) | 22 | 10,16 € | 3 680 € | 0,006 |
| Fausses alertes (FP) | 3 | 0,77 € | 3,54 € | 0,98 |

- Les fraudes manquées ont un **score quasi nul** (médiane 0,006) : ce n'est pas un problème de seuil mais de séparabilité.
  Les baisser de seuil ne les récupérerait qu'au prix de centaines de fausses alertes.
- Les fraudes détectées sont surtout des **micro-montants** (tests de carte) ; les fraudes manquées portent des montants
  plus élevés → elles représentent presque la moitié de l'exposition. Piste : un modèle ou un seuil dépendant du montant
  (coût asymétrique), et surtout des variables comportementales client.
- Les 3 fausses alertes sont de très petits montants : la friction client est limitée.

## 10. Monitoring (Phase 10)

Dashboard autonome : [`dashboard/monitoring_dashboard.html`](../dashboard/monitoring_dashboard.html).
La période de test est rejouée heure par heure, avec la période de validation comme référence :

- nombre d'alertes par heure vs attendu (alarme si écart > 3σ binomial) ;
- quantiles du score (p99, p99,9) ;
- **PSI** du score et de 6 variables clés (vigilance ≥ 0,10, alerte ≥ 0,25) ;
- précision horaire et **rappel glissant 3 h** quand les labels arrivent (alarme si < 60 %).

Résultats : sur le flux réel, le PSI reste < 0,10 (pas de drift) ; une alarme de taux d'alerte à l'heure 41 (14 alertes,
pic réel de fraudes : 17 cette heure-là — l'alarme est justifiée). Un **scénario de dérive simulée** (montants +60 %,
décalage de V14 à partir de l'heure 44) fait passer le PSI à ~1,0 et déclenche immédiatement les alarmes.

Choix méthodologique : la référence est la validation, pas le train. Avec le train (qui contient la nuit), V12 affichait
un PSI ≈ 0,27 à toute heure — **faux drift dû à la saisonnalité intra-journalière**. En production on comparerait à la
même plage horaire des semaines précédentes. Les variables de volume du flux ne sont pas suivies par PSI pour la même raison.

![PSI](figures/mon_psi.png)
![PSI simulé](figures/mon_psi_simulated_drift.png)

## 11. Système de scoring

`src/predict.py` (`FraudScorer`) — reçoit une transaction, met à jour un buffer des 10 dernières minutes pour les
variables de flux, calcule le score, applique la règle à deux paliers et renvoie les 5 contributions SHAP principales.
`src/api.py` expose `POST /score` (FastAPI). Un test vérifie que les variables calculées en ligne sont **identiques** à
celles du batch (pas de décalage entraînement / production).

## 12. Limites

- Données de **2 jours en 2013**, cartes européennes : non représentatives d'une banque marocaine ni des fraudes actuelles.
- Variables **anonymisées par ACP** : pas d'interprétation métier, pas de feature engineering comportemental possible.
- Pas d'identifiant client ni de canal / pays / commerçant.
- Petits effectifs de fraude en validation (57) et test (75) → incertitude importante sur toutes les métriques.
- Les labels sont supposés disponibles immédiatement ; en réalité ils arrivent avec délai (contestations, chargebacks).
- Les coûts sont des hypothèses ; le gain simulé n'est **pas** un gain financier réel.

## 13. Pistes d'extension

1. Données transactionnelles avec identifiant client → variables comportementales (vélocité, écart au profil, nouveauté du commerçant/pays).
2. Seuils dépendants du montant ou du segment client ; coût de la fraude modélisé par montant.
3. Validation sur plusieurs semaines (walk-forward) et gestion du délai des labels.
4. Industrialisation : MLflow (suivi des expériences), Docker + FastAPI, monitoring planifié.
5. Détection d'anomalies pour les schémas nouveaux (évaluée sur des fraudes absentes de l'entraînement).
