"""Safe model loading and prediction helpers."""
import json
import joblib
import pandas as pd
from .config import FEATURES, MODELS_DIR

LOW_CONFIDENCE_THRESHOLD = 0.60

def load_model(path=None):
    path = path or MODELS_DIR / "best_model.joblib"
    if not path.exists():
        raise FileNotFoundError("Eğitilmiş model bulunamadı. Önce train.py çalıştırın.")
    try:
        return joblib.load(path)
    except Exception as exc:
        raise RuntimeError("Model dosyası bozuk veya uyumsuz.") from exc

def load_metadata(path=None):
    path = path or MODELS_DIR / "model_metadata.json"
    if not path.exists():
        raise FileNotFoundError("Model metadata dosyası bulunamadı.")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError("Model metadata dosyası okunamadı.") from exc

def predict(model, values):
    row = pd.DataFrame([values], columns=FEATURES)
    label = int(model.predict(row)[0])
    probabilities = model.predict_proba(row)[0]
    return label, {int(c): float(p) for c, p in zip(model.classes_, probabilities)}

def is_low_confidence(probabilities, threshold: float = LOW_CONFIDENCE_THRESHOLD) -> bool:
    """Return whether the largest class probability is below the UI heuristic."""
    if not probabilities:
        raise ValueError("En az bir sınıf olasılığı gereklidir.")
    return max(float(value) for value in probabilities.values()) < threshold
