from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BASE_DIR.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
SAMPLE_CSV = DATA_DIR / "sample_emails.csv"
MODEL_PATH = MODEL_DIR / "spam_pipeline.joblib"
