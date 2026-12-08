"""Logica de previsao do servico PMS (sem dependencia de FastAPI).

Carrega o binario treinado (models/model.joblib) e o metadata.json gerados
por train_models.py e transforma registros (dicts com as 11 features) em
probabilidades de mudanca.
"""
import json
from pathlib import Path

import joblib
import pandas as pd


class Predictor:
    def __init__(self, model_dir):
        model_dir = Path(model_dir)
        self.model = joblib.load(model_dir / "model.joblib")
        self.meta = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
        self.features = list(self.meta["features"])
        self.threshold = float(self.meta.get("threshold", 0.5))
        self.name = self.meta["champion"]

    def predict(self, records):
        """records: lista de dicts com as features. Devolve uma lista de dicts."""
        rows = []
        for r in records:
            r = dict(r)
            # lines_churn e derivada: se nao vier, calcula (adicionadas + removidas).
            if r.get("lines_churn") is None:
                r["lines_churn"] = r["lines_added"] + r["lines_deleted"]
            rows.append(r)
        # columns=... garante a mesma ordem de colunas usada no treino.
        frame = pd.DataFrame(rows, columns=self.features)
        proba = self.model.predict_proba(frame)[:, 1]
        out = []
        for p in proba:
            will_change = bool(p >= self.threshold)
            out.append({
                "probability_change": round(float(p), 4),
                "will_change": will_change,
                "threshold": self.threshold,
                "model": self.name,
                "interpretation": (
                    "Arquivo provavelmente sera modificado no proximo periodo (label=1)."
                    if will_change else
                    "Arquivo provavelmente nao sera modificado no proximo periodo (label=0)."
                ),
            })
        return out

    def predict_one(self, record):
        return self.predict([record])[0]
