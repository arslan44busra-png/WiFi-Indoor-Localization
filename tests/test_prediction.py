import pytest
from src.prediction import is_low_confidence, load_model, load_metadata, predict
from src.validation import validate_rssi

def test_missing_model_has_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError): load_model(tmp_path/"missing.joblib")

def test_validation_preserves_order():
    values=[-31,-42,-53,-64,-75,-86,-97]
    ok,parsed=validate_rssi(values)
    assert ok and parsed==values

def test_saved_model_predicts_four_room_probabilities():
    model=load_model()
    room,probabilities=predict(model,[-64,-56,-61,-66,-71,-82,-81])
    assert room in {1,2,3,4}
    assert list(probabilities)==[1,2,3,4]
    assert sum(probabilities.values())==pytest.approx(1.0,abs=1e-6)

def test_corrupted_model_is_reported_without_raw_exception(tmp_path):
    corrupt=tmp_path/"corrupt.joblib"
    corrupt.write_bytes(b"not a joblib model")
    with pytest.raises(RuntimeError,match="bozuk veya uyumsuz"):
        load_model(corrupt)

def test_metadata_file_errors_are_actionable(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_metadata(tmp_path/"missing.json")
    corrupt=tmp_path/"broken.json"
    corrupt.write_text("{",encoding="utf-8")
    with pytest.raises(RuntimeError,match="metadata"):
        load_metadata(corrupt)

def test_metadata_feature_order_matches_model_contract():
    from src.config import FEATURES
    assert load_metadata()["feature_order"]==FEATURES

def test_low_confidence_heuristic_threshold_boundary():
    assert is_low_confidence({1:0.59,2:0.25,3:0.10,4:0.06})
    assert not is_low_confidence({1:0.60,2:0.20,3:0.10,4:0.10})
    assert not is_low_confidence({1:0.91,2:0.04,3:0.03,4:0.02})
