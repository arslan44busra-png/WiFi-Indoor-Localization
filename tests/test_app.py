from pathlib import Path
from streamlit.testing.v1 import AppTest
from src.config import MODELS_DIR, RESULTS_DIR, ROOT_DIR

def test_app_source_has_required_sections():
    text=(Path(__file__).resolve().parents[1]/"app.py").read_text(encoding="utf-8")
    for section in ["Konum Tahmini","Örnek Veriler","Model Performansı","Proje Hakkında"]:
        assert section in text
    assert "-120 ≤ RSSI < 0 dBm" in text
    assert "-35 dBm, -85 dBm'den daha güçlüdür" in text
    assert "Eğitimde gözlenen" in text
    assert "floor-room-active" in text
    assert "%60'ın altında" in text

def test_community_cloud_artifacts_and_requirements_exist():
    for path in [
        MODELS_DIR/"best_model.joblib",
        MODELS_DIR/"model_metadata.json",
        RESULTS_DIR/"metrics.json",
        RESULTS_DIR/"model_comparison.csv",
        RESULTS_DIR/"demo_samples.csv",
        RESULTS_DIR/"model_comparison.png",
        RESULTS_DIR/"confusion_matrix.png",
        ROOT_DIR/"requirements.txt",
    ]:
        assert path.is_file(), f"Eksik deployment dosyası: {path.name}"

def test_streamlit_app_runs_and_rejects_empty_fields():
    app_path=Path(__file__).resolve().parents[1]/"app.py"
    at=AppTest.from_file(str(app_path),default_timeout=30).run()
    assert not at.exception
    assert len(at.text_input)==7
    at.button[0].click().run()
    assert any("WiFi 1" in item.value for item in at.error)

def test_streamlit_app_accepts_valid_values_and_predicts():
    app_path=Path(__file__).resolve().parents[1]/"app.py"
    at=AppTest.from_file(str(app_path),default_timeout=30).run()
    values=[-64,-56,-61,-66,-71,-82,-81]
    for i,value in enumerate(values):
        at.text_input(key=f"rssi_{i}").set_value(str(value))
    at.button[0].click().run()
    assert not at.exception
    assert any(item.value in {"Oda 1", "Oda 2", "Oda 3", "Oda 4"} for item in at.success)
    assert any(item.label=="Bu tahminin olasılığı" for item in at.metric)

def test_streamlit_app_shows_low_confidence_heuristic(monkeypatch):
    import src.prediction as prediction
    monkeypatch.setattr(
        prediction,
        "predict",
        lambda model, values: (1, {1:0.59,2:0.20,3:0.12,4:0.09}),
    )
    app_path=Path(__file__).resolve().parents[1]/"app.py"
    at=AppTest.from_file(str(app_path),default_timeout=30).run()
    for i,value in enumerate([-64,-56,-61,-66,-71,-82,-81]):
        at.text_input(key=f"rssi_{i}").set_value(str(value))
    at.button[0].click().run()
    assert any("arayüz için belirlenmiş sezgisel bir uyarıdır" in item.value for item in at.warning)
