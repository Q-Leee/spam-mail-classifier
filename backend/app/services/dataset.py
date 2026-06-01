from __future__ import annotations

from pathlib import Path

import pandas as pd

from app.config import DATA_DIR, PROJECT_ROOT, SAMPLE_CSV
from app.services.preprocess import preprocess_email

_TEXT_COLUMNS = ("text", "message", "body", "content", "email", "mail")
_LABEL_COLUMNS = ("label", "class", "category", "spam")

_LABEL_MAP = {
    "ham": "ham",
    "not spam": "ham",
    "not_spam": "ham",
    "legit": "ham",
    "0": "ham",
    "spam": "spam",
    "1": "spam",
}


def _pick_column(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    lower = {c.lower(): c for c in columns}
    for name in candidates:
        if name in lower:
            return lower[name]
    return None


def _normalize_label(value) -> str | None:
    if pd.isna(value):
        return None
    key = str(value).strip().lower()
    return _LABEL_MAP.get(key)


def load_labeled_csv(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, engine="python", on_bad_lines="skip")
    text_col = _pick_column(list(raw.columns), _TEXT_COLUMNS)
    label_col = _pick_column(list(raw.columns), _LABEL_COLUMNS)
    if not text_col or not label_col:
        raise ValueError(f"{path.name} needs text + label columns")

    text = raw[text_col].fillna("").astype(str)
    labels = raw[label_col].map(_normalize_label)
    df = pd.DataFrame({"text": text, "label": labels})
    df["text"] = df["text"].map(preprocess_email)
    df = df.dropna(subset=["label"])
    df = df[df["text"].str.len() >= 3]
    df["label"] = df["label"].astype(str).str.lower()
    df = df[df["label"].isin(("ham", "spam"))]
    return df.drop_duplicates(subset=["text"]).reset_index(drop=True)


def discover_training_files() -> list[Path]:
    seen: set[Path] = set()
    ordered: list[Path] = []

    def add(path: Path) -> None:
        resolved = path.resolve()
        if path.exists() and resolved not in seen and path.suffix.lower() == ".csv":
            seen.add(resolved)
            ordered.append(path)

    if DATA_DIR.exists():
        for path in sorted(DATA_DIR.glob("*.csv")):
            if path.name.startswith("_") or ".cache" in path.parts:
                continue
            add(path)
    for path in sorted(PROJECT_ROOT.glob("*.csv")):
        add(path)
    if not ordered and SAMPLE_CSV.exists():
        add(SAMPLE_CSV)
    return ordered


def load_training_dataframe(csv_path: Path | None = None) -> tuple[pd.DataFrame, str, list[dict]]:
    if csv_path is not None:
        df = load_labeled_csv(csv_path)
        return df, csv_path.name, [{"file": csv_path.name, "rows": len(df)}]

    files = discover_training_files()
    if not files:
        raise FileNotFoundError("No CSV found. Add files under backend/data/.")

    frames: list[pd.DataFrame] = []
    sources: list[dict] = []
    for path in files:
        try:
            part = load_labeled_csv(path)
        except Exception as exc:
            sources.append({"file": path.name, "rows": 0, "error": str(exc)})
            continue
        if part.empty:
            sources.append({"file": path.name, "rows": 0, "skipped": "empty"})
            continue
        frames.append(part)
        sources.append({"file": path.name, "rows": len(part)})

    if not frames:
        raise ValueError("All training files failed or were empty.")

    merged = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["text"])
    names = ", ".join(s["file"] for s in sources if s.get("rows"))
    return merged.reset_index(drop=True), names, sources
