"""Configuration centrale du projet Fraud Detection."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "creditcard.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"
DASHBOARD_DIR = ROOT / "dashboard"

RANDOM_STATE = 42
TARGET = "Class"

# Découpage chronologique (fractions de la période, triée par Time)
TRAIN_FRAC = 0.60   # ~ premières 60 % des transactions
VALID_FRAC = 0.20   # validation : sélection de modèle + choix du seuil
# le reste (20 %) = test final, jamais utilisé pour une décision

# Hypothèses de coût (SIMULATION, pas des montants réels)
COST_INVESTIGATION = 5.0      # coût d'analyse d'une alerte (TP ou FP), en €
COST_FP_FRICTION = 10.0       # coût client d'un faux positif (gêne, appel, risque d'attrition)
FRAUD_LOSS_RATE = 1.0         # part du montant perdu sur une fraude non détectée
MIN_FRAUD_LOSS = 25.0         # perte minimale par fraude manquée (frais de traitement, chargeback)

for d in (PROCESSED_DIR, MODELS_DIR, FIG_DIR, TABLES_DIR, DASHBOARD_DIR):
    d.mkdir(parents=True, exist_ok=True)
