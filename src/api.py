"""API expérimentale de scoring (FastAPI). Lancer : uvicorn src.api:app --reload"""
from fastapi import FastAPI
from pydantic import BaseModel, Field

from .predict import FraudScorer

app = FastAPI(title="Fraud Detection — prototype expérimental")
scorer = FraudScorer()


class Transaction(BaseModel):
    Time: float = Field(..., description="Secondes depuis le début du flux")
    Amount: float = Field(..., ge=0)
    V1: float; V2: float; V3: float; V4: float; V5: float; V6: float; V7: float  # noqa: E702
    V8: float; V9: float; V10: float; V11: float; V12: float; V13: float; V14: float  # noqa: E702
    V15: float; V16: float; V17: float; V18: float; V19: float; V20: float; V21: float  # noqa: E702
    V22: float; V23: float; V24: float; V25: float; V26: float; V27: float; V28: float  # noqa: E702


@app.get("/health")
def health():
    return {"status": "ok", "seuil_alerte": scorer.alert_thr, "seuil_blocage": scorer.block_thr}


@app.post("/score")
def score(tx: Transaction):
    return scorer.score(tx.model_dump())
