"""FastAPI backend & static UI host for IMDB BiLSTM Sentiment Analysis.

Designed for single-service deployment on Render (free tier friendly):
- Serves the web UI from `./static` at `/`
- Exposes REST endpoints under `/api/*`
- Loads `tokenizer.pkl` in pure Python and `.keras` weights via NumPy (with
  optional TensorFlow fallback)
"""

from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from model_engine import SentimentModelManager
from tokenizer_loader import SentimentTokenizer

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

MODEL_PATH = Path(os.getenv("MODEL_PATH", str(BASE_DIR / "sentiment_lstm_model.keras")))
TOKENIZER_PATH = Path(os.getenv("TOKENIZER_PATH", str(BASE_DIR / "tokenizer.pkl")))
METADATA_PATH = Path(os.getenv("METADATA_PATH", str(BASE_DIR / "model_metadata.json")))
MODEL_URL = os.getenv("MODEL_URL", "").strip() or None
MAX_LEN = int(os.getenv("MAX_LEN", "200"))
MAX_WORDS = int(os.getenv("MAX_WORDS", "5000"))

DEFAULT_TRAINING_METRICS = {
    "version": "v1",
    "epochs": 5,
    "batch_size": 64,
    "val_accuracy": 0.8743,
    "val_loss": 0.3278,
    "train_split": 40000,
    "test_split": 10000,
}

SAMPLE_REVIEWS = [
    {
        "title": "Glowing Review",
        "text": "This movie had great acting and a gripping story.",
        "source": "Notebook test sample",
    },
    {
        "title": "Mixed Turnaround",
        "text": "Slow start, honestly thought I'd quit, but the ending saved it.",
        "source": "Notebook test sample",
    },
    {
        "title": "Harsh Pan",
        "text": "Complete waste of two hours, terrible pacing.",
        "source": "Notebook test sample",
    },
    {
        "title": "Nuanced Praise",
        "text": (
            "The cinematography is breathtaking and the score lingers long after the credits roll. "
            "A few middle scenes drag slightly, yet the lead performances carry every quiet moment "
            "with remarkable warmth and restraint."
        ),
        "source": "Example review",
    },
    {
        "title": "Underwhelming Sequel",
        "text": (
            "Despite a hefty budget and a talented cast, the script feels completely recycled. "
            "Dialogue swings between clunky exposition and forced jokes, leaving zero emotional "
            "stakes by the noisy third act."
        ),
        "source": "Example review",
    },
]

tokenizer: SentimentTokenizer | None = None
tokenizer_error: str | None = None
training_metrics: dict[str, Any] = dict(DEFAULT_TRAINING_METRICS)
active_max_len: int = MAX_LEN
model_manager = SentimentModelManager(model_path=MODEL_PATH, model_url=MODEL_URL)


@asynccontextmanager
async def lifespan(_: FastAPI):
    global tokenizer, tokenizer_error, training_metrics, active_max_len
    try:
        tokenizer = SentimentTokenizer.from_pickle(TOKENIZER_PATH, fallback_num_words=MAX_WORDS)
        tokenizer_error = None
    except Exception as exc:
        tokenizer = None
        tokenizer_error = str(exc)

    status = model_manager.load()
    if status.architecture and isinstance(status.architecture.get("max_len"), int):
        active_max_len = status.architecture["max_len"]
    else:
        active_max_len = MAX_LEN

    training_metrics = dict(DEFAULT_TRAINING_METRICS)
    if METADATA_PATH.exists():
        try:
            loaded_meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded_meta, dict):
                training_metrics.update(loaded_meta.get("training_metrics", loaded_meta))
                if isinstance(loaded_meta.get("max_len"), int):
                    active_max_len = loaded_meta["max_len"]
        except Exception:
            pass
    yield


app = FastAPI(
    title="ReelSense — IMDB Sentiment Studio",
    description="Bidirectional LSTM movie review sentiment analyzer powered by Keras + FastAPI.",
    version="1.0.0",
    lifespan=lifespan,
)

cors_origins_env = os.getenv("CORS_ORIGINS", "").strip()
if cors_origins_env:
    origins = [origin.strip() for origin in cors_origins_env.split(",") if origin.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )


class TextRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000, description="Movie review text")


class BatchRequest(BaseModel):
    reviews: list[str] = Field(
        ...,
        min_length=1,
        max_length=50,
        description="List of movie reviews (up to 50 per request)",
    )


def _classify_score(prob_positive: float) -> dict[str, Any]:
    prob = float(max(0.0, min(1.0, prob_positive)))
    is_positive = prob >= 0.5
    label = "Positive" if is_positive else "Negative"
    confidence = prob if is_positive else (1.0 - prob)

    if confidence >= 0.85:
        tier = "High confidence"
    elif confidence >= 0.65:
        tier = "Moderate confidence"
    else:
        tier = "Borderline"

    return {
        "label": label,
        "score": round(prob, 4),
        "positive_pct": round(prob * 100, 1),
        "negative_pct": round((1.0 - prob) * 100, 1),
        "confidence": round(confidence, 4),
        "confidence_pct": round(confidence * 100, 1),
        "confidence_tier": tier,
    }


def _require_tokenizer() -> SentimentTokenizer:
    if tokenizer is None:
        raise HTTPException(
            status_code=503,
            detail=f"Tokenizer is unavailable: {tokenizer_error or 'tokenizer.pkl not loaded.'}",
        )
    return tokenizer


def _require_model() -> None:
    status = model_manager.status()
    if not status.loaded:
        raise HTTPException(
            status_code=503,
            detail=status.error or "Model file is not loaded.",
        )


@app.get("/api/health")
def health() -> dict[str, Any]:
    model_status = model_manager.status()
    return {
        "status": "ok",
        "tokenizer_loaded": tokenizer is not None,
        "tokenizer_error": tokenizer_error,
        "model_loaded": model_status.loaded,
        "model_exists": model_status.model_exists,
        "engine": model_status.engine,
        "model_error": model_status.error,
    }


@app.get("/api/model-info")
def model_info() -> dict[str, Any]:
    model_status = model_manager.status()
    return {
        "name": "IMDB BiLSTM Sentiment Classifier",
        "dataset": "IMDB Dataset of 50K Movie Reviews",
        "architecture": model_status.architecture
        or {
            "layers": [
                f"Embedding(input_dim={MAX_WORDS}, output_dim=128)",
                "Bidirectional(LSTM(64, dropout=0.2))",
                "Dropout(0.5)",
                "Dense(1, activation='sigmoid')",
            ],
            "total_params": 738945,
        },
        "training_metrics": training_metrics,
        "preprocessing": {
            "max_words": tokenizer.num_words if tokenizer else MAX_WORDS,
            "max_len": active_max_len,
            "padding": "post",
            "truncating": "post",
            "oov_token": tokenizer.oov_token if tokenizer else "<OOV>",
            "vocab_entries": len(tokenizer.word_index) if tokenizer else 0,
            "documents_fit": tokenizer.document_count if tokenizer else 0,
        },
        "runtime": {
            "tokenizer_loaded": tokenizer is not None,
            "model_loaded": model_status.loaded,
            "model_exists": model_status.model_exists,
            "model_filename": MODEL_PATH.name,
            "engine": model_status.engine,
            "error": model_status.error,
        },
        "samples": SAMPLE_REVIEWS,
    }


@app.post("/api/tokenize")
def tokenize_review(payload: TextRequest) -> dict[str, Any]:
    tok = _require_tokenizer()
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Please enter a non-empty review.")

    inspection = tok.inspect(text, max_len=active_max_len)
    return {
        "total_tokens": inspection.total_tokens,
        "kept_count": inspection.kept_count,
        "in_vocab_count": inspection.in_vocab_count,
        "oov_count": inspection.oov_count,
        "truncated_count": inspection.truncated_count,
        "max_len": inspection.max_len,
        "coverage_pct": round(
            (inspection.in_vocab_count / inspection.kept_count * 100) if inspection.kept_count else 0.0,
            1,
        ),
        "tokens": inspection.kept_tokens,
    }


@app.post("/api/predict")
def predict_review(payload: TextRequest) -> dict[str, Any]:
    tok = _require_tokenizer()
    _require_model()

    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Please enter a non-empty review.")

    t0 = time.perf_counter()
    inspection = tok.inspect(text, max_len=active_max_len)
    seq_arr = np.asarray([inspection.sequence], dtype=np.int32)
    prob = float(model_manager.predict(seq_arr)[0])
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    verdict = _classify_score(prob)
    status = model_manager.status()
    return {
        "text": text,
        **verdict,
        "latency_ms": latency_ms,
        "engine": status.engine,
        "tokenization": {
            "total_tokens": inspection.total_tokens,
            "kept_count": inspection.kept_count,
            "in_vocab_count": inspection.in_vocab_count,
            "oov_count": inspection.oov_count,
            "truncated_count": inspection.truncated_count,
            "max_len": inspection.max_len,
            "coverage_pct": round(
                (inspection.in_vocab_count / inspection.kept_count * 100) if inspection.kept_count else 0.0,
                1,
            ),
            "tokens": inspection.kept_tokens,
        },
    }


@app.post("/api/batch")
def predict_batch(payload: BatchRequest) -> dict[str, Any]:
    tok = _require_tokenizer()
    _require_model()

    cleaned = [r.strip() for r in payload.reviews if r and r.strip()]
    if not cleaned:
        raise HTTPException(status_code=422, detail="Provide at least one non-empty review.")
    if len(cleaned) > 50:
        raise HTTPException(status_code=422, detail="Maximum 50 reviews per batch request.")

    t0 = time.perf_counter()
    inspections = [tok.inspect(text, max_len=active_max_len) for text in cleaned]
    seq_arr = np.asarray([ins.sequence for ins in inspections], dtype=np.int32)
    probs = model_manager.predict(seq_arr)
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    results = []
    pos_count = 0
    for idx, (text, ins, prob) in enumerate(zip(cleaned, inspections, probs)):
        verdict = _classify_score(float(prob))
        if verdict["label"] == "Positive":
            pos_count += 1
        results.append(
            {
                "index": idx + 1,
                "text": text,
                **verdict,
                "token_count": ins.kept_count,
                "oov_count": ins.oov_count,
                "truncated_count": ins.truncated_count,
            }
        )

    avg_score = float(np.mean(probs))
    return {
        "results": results,
        "summary": {
            "total": len(results),
            "positive": pos_count,
            "negative": len(results) - pos_count,
            "avg_score": round(avg_score, 4),
            "avg_positive_pct": round(avg_score * 100, 1),
            "latency_ms": latency_ms,
        },
        "engine": model_manager.status().engine,
    }


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_path))
