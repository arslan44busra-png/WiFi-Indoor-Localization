"""Data validation and leakage-aware split preparation."""
from sklearn.model_selection import train_test_split
from .config import FEATURES, TARGET

def split_dataset(frame, test_size: float = 0.2, random_state: int = 42):
    clean = frame.dropna(subset=FEATURES + [TARGET]).copy()
    # Keep identical fingerprints in one partition to avoid train/test leakage.
    groups = clean[FEATURES].astype(str).agg("|".join, axis=1)
    unique = clean.loc[~groups.duplicated()].copy()
    # Grouped stratification by fingerprint is preferred; stratify unique fingerprints by room.
    train, test = train_test_split(unique, test_size=test_size, random_state=random_state,
                                   stratify=unique[TARGET])
    return train[FEATURES], test[FEATURES], train[TARGET], test[TARGET], clean, unique
