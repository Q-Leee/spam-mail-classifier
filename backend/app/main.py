from __future__ import annotations

import io
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.services.classifier import classify_texts, summarize, train_and_save
from app.services.dataset import discover_training_files

app = FastAPI(title="Spam Mail Classifier API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5174", "http://localhost:5174"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ClassifyRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=200)


class ClassifyResponse(BaseModel):
    results: list[dict]
    summary: dict


@app.get("/health")
def health():
    files = discover_training_files()
    return {
        "status": "ok",
        "service": "spam-mail-classifier",
        "training_files": [p.name for p in files],
    }


@app.post("/train")
def train():
    info = train_and_save()
    return {"status": "trained", **info}


@app.post("/classify", response_model=ClassifyResponse)
def classify(body: ClassifyRequest):
    results = classify_texts(body.texts)
    if not results:
        raise HTTPException(status_code=400, detail="No valid email text to classify")
    return ClassifyResponse(results=results, summary=summarize(results))


@app.post("/classify/csv", response_model=ClassifyResponse)
async def classify_csv(file: Annotated[UploadFile, File(...)]):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file")

    try:
        df = pd.read_csv(io.BytesIO(raw), engine="python", on_bad_lines="skip")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV: {exc}") from exc

    col = None
    for candidate in ("text", "message", "body", "content", "email", "mail"):
        if candidate in df.columns:
            col = candidate
            break
    if col is None:
        col = df.columns[0]

    texts = df[col].astype(str).tolist()
    results = classify_texts(texts)
    if not results:
        raise HTTPException(status_code=400, detail="No valid rows in CSV")
    return ClassifyResponse(results=results, summary=summarize(results))
