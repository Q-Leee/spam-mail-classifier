# Spam Mail Classifier

Classic **spam vs ham** email classification with preprocessing, TF-IDF features, and **Multinomial Naive Bayes** — the textbook NLP spam pipeline.

## Stack

| Layer | Tech |
|-------|------|
| Backend | FastAPI, scikit-learn |
| Model | TF-IDF + **MultinomialNB** |
| Frontend | React, Vite, Recharts |
| Preprocess | lowercase, strip HTML, URL/email tokens |

## Quick start (Windows)

### Backend

```powershell
cd c:\Users\gudrb\Desktop\projects\spam-mail-classifier\backend
.\run.ps1
```

API: http://127.0.0.1:8012/health  
Docs: http://127.0.0.1:8012/docs

### Frontend (new terminal)

```powershell
cd c:\Users\gudrb\Desktop\projects\spam-mail-classifier\frontend
npm install
npm run dev
```

UI: http://127.0.0.1:5174

## ML pipeline

```text
email text
  → preprocess (HTML/URL/email normalization)
  → TF-IDF vector
  → Multinomial Naive Bayes → ham | spam
  → optional phrase rules (obvious spam keywords)
```

## Classifier choice: Naive Bayes vs Logistic Regression

We ran a **swap experiment** on the same data and TF-IDF settings (80/20 stratified split, `random_state=42`, ML only — no phrase rules):

| Task | Role | Classifier | Samples | Accuracy | F1 | Train time |
|------|------|------------|---------|----------|-----|------------|
| Sentiment (3-class) | default | Logistic Regression | 26,714 | 90.29% | 0.749 (macro) | ~19s |
| Sentiment (3-class) | swapped | Multinomial NB | 26,714 | 90.49% | 0.601 (macro) | ~18s |
| **Spam (ham/spam)** | **default** | **Multinomial NB** | **35,296** | **94.73%** | **0.941 (spam)** | **~20s** |
| **Spam (ham/spam)** | swapped | Logistic Regression | 35,296 | **98.07%** | **0.978 (spam)** | ~20s |

On our merged Enron + SMS dataset (~35k rows), **Logistic Regression scores higher** on both accuracy and spam F1. So why keep Naive Bayes in this project?

### Why Naive Bayes anyway?

1. **Classic spam baseline** — TF-IDF + Multinomial NB is the textbook pipeline (Paul Graham-era spam filters, tutorials, courses). It signals you know the standard NLP spam approach, not just “pick the highest test score.”
2. **Cold start** — NB trains reliably on **small** labeled sets (hundreds of emails). LR needs more data and tuning (`class_weight`, regularization) before it is stable.
3. **Speed & simplicity** — word-count statistics, fast train/predict, easy to debug and explain (“`free` is more likely under spam”).
4. **Short text** — SMS-style spam with obvious keyword signals fits NB’s bag-of-words assumption well. LR pulls ahead when the corpus grows (e.g. long Enron threads) and decision boundaries get richer.
5. **Portfolio story** — this repo pairs with [Sentiment Dashboard](../sentiment-dashboard): **LR for 3-class sentiment**, **NB for binary spam**. Same TF-IDF feature family, different classifiers chosen for task context — not one-size-fits-all.

If maximum accuracy on the current ~35k corpus is the only goal, switching spam to `LogisticRegression(max_iter=1000)` is a justified upgrade. We keep NB here as the **documented baseline** and compare against LR when evaluating models.

## Training data

Place CSV files in `backend/data/` (merged on train).

| Column | Values |
|--------|--------|
| `text` / `message` / `body` | Email body |
| `label` / `class` | `ham` or `spam` |

Sample: `backend/data/sample_emails.csv` (35 examples).

Download public datasets (SMS Spam Collection + Enron spam):

```powershell
cd backend
.\.venv\Scripts\python.exe scripts\download_datasets.py
```

Merged training (~35k rows): `sms_spam.csv`, `enron_spam.csv`, `sample_emails.csv`.

```powershell
cd backend
.\.venv\Scripts\python.exe scripts\train.py
```

## API

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Status |
| POST | `/train` | Retrain from CSVs |
| POST | `/classify` | `{ "texts": ["..."] }` |
| POST | `/classify/csv` | Upload CSV |

## Project layout

```text
spam-mail-classifier/
  backend/
    app/services/
      preprocess.py      # email cleaning
      classifier.py      # train + predict
      dataset.py         # CSV loader
    data/sample_emails.csv
    scripts/train.py
    run.ps1
  frontend/
```

## vs Sentiment Dashboard

| | Sentiment | Spam |
|---|-----------|------|
| Task | positive / neutral / negative | ham / spam |
| Classifier | Logistic Regression | **Naive Bayes** (classic spam) |
| Preprocess | contractions, negation rules | URLs, HTML, email tokens |
| Port | 8011 | **8012** |
