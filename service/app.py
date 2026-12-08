"""Modulo de Servico (PMS): API que encapsula o modelo treinado.

Rodar (a partir da RAIZ do projeto):
    uvicorn service.app:app --reload
Documentacao interativa: http://127.0.0.1:8000/docs

O modelo e lido de ../models (model.joblib + metadata.json). Para usar outra
pasta, defina a variavel de ambiente PMS_MODEL_DIR.

label = 1 significa "o arquivo sera MODIFICADO no proximo periodo"
(Predicao de Mudanca de Software), nao "o arquivo tem defeito".
"""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

try:  # funciona com `uvicorn service.app:app` (raiz) e com `uvicorn app:app` (dentro de service/)
    from .predictor import Predictor
except ImportError:
    from predictor import Predictor

MODEL_DIR = Path(os.environ.get("PMS_MODEL_DIR", Path(__file__).resolve().parent.parent / "models"))


class FileMetrics(BaseModel):
    """Metricas de mudanca de UM arquivo, calculadas ate a data de referencia."""

    total_changes_history: int = Field(..., ge=0, description="Total de commits que alteraram o arquivo em todo o historico")
    complexity: float = Field(..., ge=0, description="Complexidade ciclomatica (ultimo valor conhecido)")
    nloc: float = Field(..., ge=0, description="Linhas de codigo (sem comentarios/brancos)")
    n_changes: float = Field(..., ge=0, description="Commits que alteraram o arquivo na janela de observacao (6 meses)")
    lines_added: float = Field(..., ge=0, description="Linhas adicionadas na janela de observacao")
    lines_deleted: float = Field(..., ge=0, description="Linhas removidas na janela de observacao")
    n_authors: float = Field(..., ge=0, description="Autores distintos na janela de observacao")
    changes_last_30d: float = Field(..., ge=0, description="Commits que alteraram o arquivo nos ultimos 30 dias")
    lines_churn: Optional[float] = Field(None, ge=0, description="lines_added + lines_deleted (opcional: se omitido, e calculado)")
    days_since_last_change: int = Field(..., ge=0, description="Dias desde a ultima alteracao")
    file_age_days: int = Field(..., ge=0, description="Idade do arquivo em dias")

    model_config = ConfigDict(json_schema_extra={
        "example": {
            "total_changes_history": 120,
            "complexity": 85,
            "nloc": 410,
            "n_changes": 6,
            "lines_added": 90,
            "lines_deleted": 40,
            "n_authors": 3,
            "changes_last_30d": 1,
            "days_since_last_change": 12,
            "file_age_days": 2500,
        }
    })


class PredictResponse(BaseModel):
    probability_change: float = Field(..., description="Probabilidade de o arquivo ser modificado no proximo periodo")
    will_change: bool = Field(..., description="True se a probabilidade >= limiar")
    threshold: float
    model: str
    interpretation: str


class BatchRequest(BaseModel):
    files: List[FileMetrics] = Field(..., min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    predictions: List[PredictResponse]


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.predictor = Predictor(MODEL_DIR)
        app.state.load_error = None
    except Exception as exc:  # modelo ausente/incompativel: o servico sobe, mas /health acusa
        app.state.predictor = None
        app.state.load_error = f"{type(exc).__name__}: {exc}"
    yield


app = FastAPI(
    title="PMS - Predicao de Mudanca de Software",
    version="1.0.0",
    description="Prediz se um arquivo de codigo sera modificado no proximo periodo, "
                "a partir de metricas de mudanca extraidas do historico Git (projeto Flask).",
    lifespan=lifespan,
)


def _predictor() -> Predictor:
    p = app.state.predictor
    if p is None:
        raise HTTPException(status_code=503, detail=f"Modelo nao carregado ({app.state.load_error}). "
                                                    f"Pasta procurada: {MODEL_DIR}")
    return p


def _as_dict(item):
    return item.model_dump() if hasattr(item, "model_dump") else item.dict()  # pydantic v2 / v1


@app.get("/health")
def health():
    p = _predictor()
    return {"status": "ok", "model": p.name}


@app.get("/model-info")
def model_info():
    p = _predictor()
    m = p.meta
    return {
        "task": m.get("task"),
        "champion": m.get("champion"),
        "features": p.features,
        "threshold": p.threshold,
        "created_at": m.get("created_at"),
        "split": m.get("split"),
        "test_metrics": m.get("test_metrics"),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(item: FileMetrics):
    return _predictor().predict_one(_as_dict(item))


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest):
    return {"predictions": _predictor().predict([_as_dict(i) for i in req.files])}
