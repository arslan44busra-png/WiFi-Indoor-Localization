"""Project paths and shared constants."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
REPORTS_DIR = ROOT_DIR / "reports"
FEATURES = [f"wifi_{i}" for i in range(1, 8)]
TARGET = "room"
ROOM_NAMES = {1: "Oda 1", 2: "Oda 2", 3: "Oda 3", 4: "Oda 4"}
UCI_DATASET_ID = 422
UCI_URL = "https://archive.ics.uci.edu/dataset/422/wireless+indoor+localization"
