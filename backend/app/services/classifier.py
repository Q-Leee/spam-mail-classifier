from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from app.config import MODEL_PATH
from app.services.dataset import load_training_dataframe
from app.services.preprocess import preprocess_email

# Obvious spam signals the NB model may miss on short samples
_SPAM_PHRASES = (
    "click here",
    "act now",
    "you won",
    "congratulations",
    "verify your account",
    "limited time",
    "free iphone",
    "inherit",
    "bank details",
    "processing fee",
    "guaranteed profit",
    "work from home",
    "earn $",
    "nigerian",
    "lottery winner",
)


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=10000,
                    ngram_range=(1, 2),
                    min_df=1,
                    sublinear_tf=True,
                    preprocessor=preprocess_email,
                ),
            ),
            ("clf", MultinomialNB()),
        ]
    )


def _rule_label(text: str) -> str | None:
    norm = preprocess_email(text)
    hits = sum(1 for p in _SPAM_PHRASES if p in norm)
    if hits >= 2:
        return "spam"
    if hits == 1 and len(norm.split()) < 20:
        return "spam"
    return None


def train_and_save(csv_path: Path | None = None, model_path: Path | None = None) -> dict:
    model_path = model_path or MODEL_PATH

    df, source, file_stats = load_training_dataframe(csv_path)
    label_counts = df["label"].value_counts().to_dict()

    X = df["text"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)
    accuracy = float(pipe.score(X_test, y_test))
    y_pred = pipe.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, model_path)

    return {
        "samples": len(df),
        "accuracy": round(accuracy, 4),
        "model_path": str(model_path),
        "dataset": source,
        "sources": file_stats,
        "labels": {str(k): int(v) for k, v in label_counts.items()},
        "spam_f1": round(float(report.get("spam", {}).get("f1-score", 0)), 4),
    }


def load_pipeline() -> Pipeline:
    if not MODEL_PATH.exists():
        train_and_save()
    return joblib.load(MODEL_PATH)


def classify_texts(texts: list[str]) -> list[dict]:
    pipe = load_pipeline()
    pairs = [(raw, preprocess_email(raw)) for raw in texts if raw and raw.strip()]
    if not pairs:
        return []

    raw_texts = [p[0] for p in pairs]
    normalized = [p[1] for p in pairs]

    labels = pipe.predict(raw_texts)
    proba = pipe.predict_proba(raw_texts)
    classes = list(pipe.classes_)

    results: list[dict] = []
    for i, (raw, norm) in enumerate(zip(raw_texts, normalized)):
        ml_label = str(labels[i])
        idx = classes.index(ml_label) if ml_label in classes else 0
        ml_confidence = round(float(proba[i][idx]), 4)

        rule = _rule_label(norm)
        if rule:
            final_label = rule
            source = "rule"
            ridx = classes.index(rule) if rule in classes else 0
            confidence = round(max(float(proba[i][ridx]), 0.9), 4)
        else:
            final_label = ml_label
            source = "model"
            confidence = ml_confidence

        results.append(
            {
                "text": raw.strip(),
                "text_normalized": norm,
                "label": final_label,
                "confidence": confidence,
                "model_confidence": ml_confidence,
                "source": source,
            }
        )
    return results


def summarize(results: list[dict]) -> dict:
    total = len(results)
    ham = sum(1 for r in results if r["label"] == "ham")
    spam = sum(1 for r in results if r["label"] == "spam")
    return {
        "total": total,
        "ham": ham,
        "spam": spam,
        "ham_pct": round(100 * ham / total, 1) if total else 0,
        "spam_pct": round(100 * spam / total, 1) if total else 0,
    }
