"""WiFiLocate AI Streamlit interface."""
import json
import os

from src.config import FEATURES, RESULTS_DIR, ROOM_NAMES, ROOT_DIR, UCI_URL

os.environ.setdefault("MPLCONFIGDIR", str(ROOT_DIR / ".mplconfig"))

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.prediction import is_low_confidence, load_metadata, load_model, predict
from src.validation import validate_rssi

BACKGROUND = "#07111f"
PANEL = "#101f33"
TEXT = "#e8f1fb"
MUTED = "#a8bbcf"
ACCENT = "#22d3ee"
GRID = "#34516b"

st.set_page_config(page_title="WiFiLocate AI", layout="wide")
st.markdown(
    """
    <style>
    .block-container {max-width: 1160px; padding-top: 1.15rem; padding-bottom: 1.5rem;}
    h1, h2, h3 {letter-spacing: 0;}
    [data-testid="stVerticalBlock"] {gap: 0.8rem;}
    div[data-testid="stMetric"] {background: #101f33; border: 1px solid #29445e;
        border-radius: 10px; padding: 0.7rem 0.9rem;}
    .floor-room {min-height: 104px; display:flex; flex-direction:column;
        justify-content:center; text-align:center; border-radius:10px;
        border:1px solid #34516b; background:#101f33; padding:14px; margin-bottom:10px;}
    .floor-room-active {border:2px solid #22d3ee; background:#123e54;}
    .floor-name {font-size:1.05rem; font-weight:650; color:#e8f1fb;}
    .floor-prob {font-size:0.92rem; color:#a8bbcf; margin-top:6px;}
    .floor-room-active .floor-prob {color:#b9f5fb;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("WiFiLocate AI")
st.caption("Makine Öğrenmesi Tabanlı Kapalı Alan Konum Tespiti")


@st.cache_resource
def get_artifacts():
    """Load the deployed estimator and its feature metadata once."""
    return load_model(), load_metadata()


try:
    model, metadata = get_artifacts()
    artifact_error = None
except Exception:
    model, metadata = None, None
    artifact_error = "Model bileşenleri yüklenemedi. Model ve metadata dosyalarının mevcut olduğunu kontrol edin."

tab_prediction, tab_examples, tab_performance, tab_about = st.tabs(
    ["Konum Tahmini", "Örnek Veriler", "Model Performansı", "Proje Hakkında"]
)

with tab_prediction:
    st.subheader("RSSI değerleri")
    st.markdown("**Geçerli giriş aralığı: `-120 ≤ RSSI < 0 dBm`.** Lütfen her alan için negatif bir sinyal değeri girin.")
    st.caption(
        "RSSI, alınan WiFi sinyal gücünü dBm cinsinden gösterir. Değer sıfıra yaklaştıkça sinyal güçlenir; "
        "örneğin **-35 dBm, -85 dBm'den daha güçlüdür**."
    )

    entered = []
    input_columns = st.columns(4)
    for index, feature in enumerate(FEATURES):
        low = metadata["feature_min"][feature] if metadata else None
        high = metadata["feature_max"][feature] if metadata else None
        help_text = "Negatif RSSI değeri girin. Örnek: -60."
        if low is not None and high is not None:
            help_text += f" Eğitim aralığı: {low:g} ile {high:g} dBm."
        with input_columns[index % 4]:
            entered.append(
                st.text_input(
                    f"WiFi {index + 1} RSSI (dBm)",
                    key=f"rssi_{index}",
                    placeholder="Örn. -60",
                    help=help_text,
                )
            )
            if low is not None and high is not None:
                st.caption(f"Eğitimde gözlenen: {low:g} … {high:g} dBm")

    run_prediction = st.button("Konumu Tahmin Et", type="primary")
    if run_prediction:
        valid, parsed = validate_rssi(entered)
        if not valid:
            st.error(parsed)
        elif model is None or metadata is None:
            st.error(artifact_error or "Model kullanılamıyor.")
        else:
            outside = []
            for index, value in enumerate(parsed):
                feature = FEATURES[index]
                low = metadata["feature_min"][feature]
                high = metadata["feature_max"][feature]
                if value < low or value > high:
                    outside.append(f"WiFi {index + 1} ({value:g} dBm; eğitim aralığı {low:g} … {high:g})")
            if outside:
                st.warning(
                    "Geçerli RSSI girdilerinden bazıları eğitim verisinde gözlenen aralığın dışında: "
                    + "; ".join(outside)
                    + ". Bu değerlerde model daha az güvenilir olabilir."
                )
            try:
                predicted_room, probabilities = predict(model, parsed)
                top_probability = probabilities[predicted_room]
                st.markdown("### Tahmin sonucu")
                result_col, probability_col = st.columns([1, 1])
                with result_col:
                    st.success(ROOM_NAMES[predicted_room])
                with probability_col:
                    st.metric("Bu tahminin olasılığı", f"{top_probability:.1%}")
                st.caption(
                    "Bu, tek tahmin için modelin ürettiği sınıf olasılığıdır; test kümesindeki genel doğrulukla aynı ölçü değildir "
                    "ve kesin doğruluk garantisi vermez."
                )
                if is_low_confidence(probabilities):
                    st.warning(
                        "En yüksek sınıf olasılığı %60'ın altında. Bu eşik arayüz için belirlenmiş sezgisel bir uyarıdır; "
                        "istatistiksel güven sınırı veya doğruluk garantisi değildir."
                    )

                left, right = st.columns(2, gap="medium")
                with left:
                    st.markdown("#### Oda olasılıkları")
                    for room_id in sorted(probabilities):
                        st.progress(
                            probabilities[room_id],
                            text=f"{ROOM_NAMES[room_id]} — {probabilities[room_id]:.1%}",
                        )
                with right:
                    st.markdown("#### Girilen sinyal değerleri")
                    fig, ax = plt.subplots(figsize=(6.2, 3.25), facecolor=BACKGROUND)
                    ax.set_facecolor(PANEL)
                    ax.bar([f"WiFi {i}" for i in range(1, 8)], parsed, color=ACCENT, width=0.68)
                    ax.set_ylabel("RSSI (dBm)", color=TEXT)
                    ax.tick_params(colors=MUTED)
                    ax.spines[:].set_color(GRID)
                    ax.grid(axis="y", color=GRID, alpha=0.55, linewidth=0.6)
                    ax.set_axisbelow(True)
                    fig.tight_layout()
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)

                st.markdown("#### Temsili kat planı")
                floor_rows = [st.columns(2, gap="small"), st.columns(2, gap="small")]
                for room_id, column in zip((1, 2, 3, 4), floor_rows[0] + floor_rows[1]):
                    room_class = "floor-room floor-room-active" if room_id == predicted_room else "floor-room"
                    column.markdown(
                        f"<div class='{room_class}'>"
                        f"<span class='floor-name'>{ROOM_NAMES[room_id]}</span>"
                        f"<span class='floor-prob'>Tahmin olasılığı: {probabilities[room_id]:.1%}</span>"
                        "</div>",
                        unsafe_allow_html=True,
                    )
                st.caption("Kat planı yalnızca temsili bir görselleştirmedir; gerçek ölçüm ortamının mimari planı değildir.")
            except Exception:
                st.error("Tahmin sırasında beklenmeyen bir sorun oluştu. Girdileri ve model dosyalarını kontrol edin.")

with tab_examples:
    st.subheader("Test kümesinden örnekler")
    sample_path = RESULTS_DIR / "demo_samples.csv"
    if sample_path.exists() and model is not None:
        demos = pd.read_csv(sample_path)
        selected = st.selectbox(
            "Oda örneği",
            sorted(demos.room.unique()),
            format_func=lambda room: ROOM_NAMES[int(room)],
        )
        row = demos[demos.room == selected].iloc[0]
        st.dataframe(row.to_frame().T, use_container_width=True, hide_index=True)
        if st.button("Bu örnekle tahmin et"):
            predicted_room, probabilities = predict(model, row[FEATURES].tolist())
            st.markdown("#### Örnek karşılaştırması")
            cols = st.columns(2)
            cols[0].metric("Gerçek oda", ROOM_NAMES[int(selected)])
            cols[1].metric("Tahmin edilen oda", ROOM_NAMES[predicted_room])
            st.caption(f"Anlık tahmin olasılığı: {probabilities[predicted_room]:.1%}; kesinlik garantisi değildir.")
    else:
        st.info("Örnek veriler model ve test sonuçları kullanılabilir olduğunda gösterilir.")

with tab_performance:
    st.subheader("Ayrılmış test kümesi değerlendirmesi")
    metrics_path = RESULTS_DIR / "metrics.json"
    if metrics_path.exists():
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        selected_metrics = data["selected_metrics"]
        st.caption(
            f"Seçilen model: {data['selected_model']} · Eğitim: {data['train_samples']} · Test: {data['test_samples']}"
        )
        cards = st.columns(4)
        metric_keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
        metric_labels = ["Test Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]
        for column, label, key in zip(cards, metric_labels, metric_keys):
            column.metric(label, f"{selected_metrics[key]:.3f}")
        st.caption("Bu bölüm genel test kümesi performansını gösterir; yukarıdaki anlık tahmin olasılığından farklıdır.")
        st.dataframe(pd.read_csv(RESULTS_DIR / "model_comparison.csv"), use_container_width=True, hide_index=True)
        for filename in ("model_comparison.png", "confusion_matrix.png"):
            image_path = RESULTS_DIR / filename
            if image_path.exists():
                st.image(str(image_path), caption=filename.replace("_", " ").replace(".png", ""))
    else:
        st.info("Model değerlendirme sonuçları henüz oluşturulmadı.")

with tab_about:
    st.subheader("Proje hakkında")
    st.markdown(
        f"""
**Amaç.** WiFi RSSI örüntülerinden UCI ölçüm ortamındaki dört oda sınıfından birini tahmin etmek.  
**RSSI ve fingerprinting.** RSSI, alıcıda ölçülen sinyal gücüdür. Birden çok erişim noktasının sinyal örüntüsü, etiketli oda örnekleriyle eşleştirilir.  
**Veri.** UCI Wireless Indoor Localization, veri kümesi 422 ([resmî kaynak]({UCI_URL})), 7 sinyal özelliği ve 4 sınıf; CC BY 4.0.  
**Algoritmalar.** Random Forest, ölçeklendirilmiş SVM ve KNN; model seçimi eğitim verisinin 5-fold CV Macro F1 ortalamasına dayanır.  
**Sınırlılıklar.** Model yalnızca bu veri toplama ortamı ve WiFi kaynakları için geçerlidir. Başka ortamlarda ek veri ve eğitim gerekir. Olasılıklar kesin doğruluk garantisi değildir.  
**Geliştirici.** Büşra Arslan, 23181616041, Gazi Üniversitesi Teknoloji Fakültesi Bilgisayar Mühendisliği.
"""
    )
