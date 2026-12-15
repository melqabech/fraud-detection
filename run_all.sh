#!/usr/bin/env bash
# Pipeline complet, dans l'ordre des phases du projet.
set -euo pipefail
cd "$(dirname "$0")"
python -m src.eda                 # Phase 2
python -m src.prepare             # Phase 3 + split chronologique
python -m src.train baseline      # Phase 4
python -m src.train imbalance     # Phase 5
python -m src.train focal         # Phase 5 (focal loss, CV)
python -m src.train tune          # Phase 5 (optimisation)
python -m src.anomaly             # Phase 6
python -m src.final               # Phases 7-9
python -m src.monitoring          # Phase 10
python -m src.report_figs         # figures de synthèse
