from __future__ import annotations

import re

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_HTML_RE = re.compile(r"<[^>]+>")
_NON_ALPHA_RE = re.compile(r"[^a-z0-9\s$!?'-]")


def preprocess_email(text: str) -> str:
    """Classic email preprocessing: normalize case, strip HTML/URLs, collapse whitespace."""
    text = text.strip().lower()
    text = _HTML_RE.sub(" ", text)
    text = _URL_RE.sub(" url ", text)
    text = _EMAIL_RE.sub(" emailaddr ", text)
    text = _NON_ALPHA_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
