import pytest
from src.config import FEATURES, PROCESSED_DIR, RAW_DIR
from src.data_loader import load_dataset

def test_official_dataset_shape_and_classes():
    if not (PROCESSED_DIR/"wifi_localization.csv").exists() and not (RAW_DIR/"wifi_localization.txt").exists():
        pytest.skip("Resmî UCI veri dosyası henüz indirilmemiş.")
    frame=load_dataset()
    assert len(FEATURES)==7 and frame.shape[1]==8
    assert len(frame)==2000
    assert set(frame.room.unique())=={1,2,3,4}
