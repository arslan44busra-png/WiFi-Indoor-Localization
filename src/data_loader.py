"""Download, normalize, and inspect the official UCI dataset."""
from pathlib import Path
import json
import io
import urllib.request
import zipfile
import pandas as pd
from .config import FEATURES, TARGET, RAW_DIR, PROCESSED_DIR, UCI_DATASET_ID, UCI_URL

def download_dataset(output_path: Path | None = None) -> pd.DataFrame:
    """Fetch dataset 422 using the official UCI Python package."""
    try:
        from ucimlrepo import fetch_ucirepo
        dataset = fetch_ucirepo(id=UCI_DATASET_ID)
        frame = dataset.data.original.copy()
    except Exception as exc:
        # Official UCI archive fallback. Never substitute generated/sample data.
        url = "https://archive.ics.uci.edu/static/public/422/wireless%2Bindoor%2Blocalization.zip"
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "WiFiLocateAI/1.0"})
            with urllib.request.urlopen(request, timeout=30) as response:
                archive = zipfile.ZipFile(io.BytesIO(response.read()))
            member = next(name for name in archive.namelist() if name.endswith("wifi_localization.txt"))
            raw = archive.read(member).decode("utf-8-sig")
            frame = pd.read_csv(io.StringIO(raw), header=None, sep=r"[\s,;]+", engine="python")
        except Exception as fallback_exc:
            raise RuntimeError(
                f"UCI indirme başarısız (ucimlrepo: {exc}; resmî arşiv: {fallback_exc})"
            ) from fallback_exc
    if frame.shape[1] != 8:
        raise ValueError(f"Beklenen 8 sütun, alınan {frame.shape[1]}")
    frame.columns = FEATURES + [TARGET]
    frame[TARGET] = pd.to_numeric(frame[TARGET], errors="raise").astype(int)
    if set(frame[TARGET].unique()) != {1, 2, 3, 4}:
        raise ValueError("UCI hedef sınıfları beklenen 1-4 aralığında değil.")
    path = output_path or RAW_DIR / "wifi_localization.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame

def load_dataset(path: Path | None = None) -> pd.DataFrame:
    path = path or PROCESSED_DIR / "wifi_localization.csv"
    if not path.exists():
        raw = RAW_DIR / "wifi_localization.txt"
        if raw.exists():
            path = raw
        else:
            return download_dataset()
    frame = pd.read_csv(path)
    if list(frame.columns) != FEATURES + [TARGET]:
        raise ValueError("Veri sütunları beklenen ad/sıralamayla eşleşmiyor.")
    return frame

def dataset_summary(frame: pd.DataFrame) -> dict:
    x = frame[FEATURES]
    return {"source": UCI_URL, "dataset_id": UCI_DATASET_ID,
            "license": "CC BY 4.0", "shape": list(frame.shape),
            "columns": list(frame.columns), "missing_cells": int(frame.isna().sum().sum()),
            "duplicate_rows": int(frame.duplicated().sum()),
            "duplicate_feature_vectors": int(frame.duplicated(FEATURES).sum()),
            "dtypes": {k: str(v) for k, v in frame.dtypes.items()},
            "rssi_min": {k: float(v) for k, v in x.min().items()},
            "rssi_max": {k: float(v) for k, v in x.max().items()},
            "rssi_mean": {k: float(v) for k, v in x.mean().items()},
            "rssi_std": {k: float(v) for k, v in x.std().items()},
            "class_counts": {str(k): int(v) for k, v in frame[TARGET].value_counts().sort_index().items()},
            "correlation": x.corr().round(4).to_dict()}

def save_summary(frame: pd.DataFrame, path: Path) -> dict:
    summary = dataset_summary(frame)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
