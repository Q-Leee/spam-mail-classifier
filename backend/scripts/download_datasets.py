"""Download and normalize public spam/ham datasets into backend/data/."""
from __future__ import annotations

import ast
import sys
import zipfile
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import DATA_DIR  # noqa: E402

SMS_ZIP_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
ENRON_CSV_URL = (
    "https://huggingface.co/datasets/bvk/ENRON-spam/resolve/main/Enron_Txt_fn.csv"
)
CACHE_DIR_NAME = ".cache"


def _cache_dir() -> Path:
    path = DATA_DIR / CACHE_DIR_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"skip (exists): {dest.name}")
        return
    print(f"downloading: {url}")
    with urlopen(url, timeout=120) as resp:
        dest.write_bytes(resp.read())
    print(f"saved: {dest} ({dest.stat().st_size // 1024} KB)")


def _parse_enron_email(value: str) -> str:
    text = str(value).strip()
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list) and parsed:
                return str(parsed[0])
        except (ValueError, SyntaxError):
            pass
    return text


def prepare_sms(out_path: Path) -> dict:
    zip_path = _cache_dir() / "sms_spam.zip"
    _download(SMS_ZIP_URL, zip_path)

    with zipfile.ZipFile(zip_path) as zf:
        name = next(n for n in zf.namelist() if "SMSSpamCollection" in n and not n.endswith("/"))
        raw = zf.read(name).decode("utf-8", errors="replace")

    rows = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        label, _, message = line.partition("\t")
        if label not in ("ham", "spam") or not message:
            continue
        rows.append({"label": label, "text": message})

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    counts = df["label"].value_counts().to_dict()
    print(f"sms_spam.csv: {len(df)} rows {counts}")
    return {"file": out_path.name, "rows": len(df), "labels": counts}


def prepare_enron(out_path: Path) -> dict:
    raw_path = _cache_dir() / "Enron_Txt_fn.csv"
    _download(ENRON_CSV_URL, raw_path)

    df = pd.read_csv(raw_path, engine="python", on_bad_lines="skip")
    if "email" not in df.columns or "label" not in df.columns:
        raise ValueError("Unexpected Enron CSV columns")

    text = df["email"].map(_parse_enron_email)
    label = df["label"].map(lambda v: "spam" if str(v).strip() in ("1", "spam") else "ham")

    out = pd.DataFrame({"text": text, "label": label})
    out = out[out["text"].str.len() >= 3]
    out = out.drop_duplicates(subset=["text"]).reset_index(drop=True)
    out.to_csv(out_path, index=False)

    counts = out["label"].value_counts().to_dict()
    print(f"enron_spam.csv: {len(out)} rows {counts}")
    return {"file": out_path.name, "rows": len(out), "labels": counts}


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    results = [
        prepare_sms(DATA_DIR / "sms_spam.csv"),
        prepare_enron(DATA_DIR / "enron_spam.csv"),
    ]
    print("done:", results)


if __name__ == "__main__":
    main()
