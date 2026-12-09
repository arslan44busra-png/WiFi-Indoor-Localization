"""Create the concise Turkish academic report from actual metrics."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from docx import Document
from docx.shared import Pt
from src.config import RESULTS_DIR,REPORTS_DIR

def main():
    path=RESULTS_DIR/"metrics.json"
    if not path.exists(): raise SystemExit("Gerçek model sonuçları yok; önce train.py çalıştırılmalı.")
    d=json.loads(path.read_text(encoding="utf-8")); doc=Document()
    sec=doc.sections[0]; sec.top_margin=Pt(42);sec.bottom_margin=Pt(42)
    style=doc.styles["Normal"];style.font.name="Times New Roman";style.font.size=Pt(10)
    doc.add_paragraph("Gazi Üniversitesi · Teknoloji Fakültesi · Bilgisayar Mühendisliği\nBüşra Arslan | 23181616041")
    doc.add_heading("WiFi Sinyal Gücünden Makine Öğrenmesi ile Kapalı Alan Konum Tespiti",0)
    sections=[("1. Projenin amacı","Yedi WiFi erişim noktasından ölçülen RSSI değerleriyle dört oda arasında sınıflandırma yapmak hedeflenmiştir. GPS'in sınırlı olduğu iç mekânlarda WiFi fingerprinting yaklaşımı incelenmiştir."),
      ("2. Veri seti","UCI Wireless Indoor Localization (ID 422) veri seti kullanılmıştır. Veri yedi RSSI özelliği ile Oda 1-4 etiketlerinden oluşur; lisansı CC BY 4.0'dır."),
      ("3. Ön işleme ve eğitim","Veri eksik kayıtlar açısından denetlenmiş, özdeş RSSI vektörleri ayrık tutulmuştur. Veri yaklaşık %80/%20 stratified eğitim/test olarak ayrılmış; Random Forest, ölçeklenmiş SVM ve KNN beş katlı CV ile karşılaştırılmıştır."),
      ("4. Model seçimi ve sonuçlar",f"Eğitim CV Macro F1 ile seçilen model: {d['selected_model']}. Eğitim/test örnek sayıları: {d['train_samples']}/{d['test_samples']}.")]
    for h,t in sections: doc.add_heading(h,2);doc.add_paragraph(t)
    table=doc.add_table(rows=1,cols=5);table.style="Light Shading Accent 1"
    for c,t in zip(table.rows[0].cells,["Model","Accuracy","Precision","Recall","Macro F1"]):c.text=t
    for m in d["metrics"]:
        cells=table.add_row().cells
        for c,t in zip(cells,[m['model'],*[f"{m[k]:.3f}" for k in ['accuracy','macro_precision','macro_recall','macro_f1']]]):c.text=t
    for h,t in [("5. Web uygulaması","Streamlit, Python modelini yerel ve etkileşimli arayüzde sunar; ayrı eğitim adımı sayesinde uygulama açılırken model eğitilmez."),("6. Girdi doğrulama","Boş, sayısal olmayan, sonsuz veya -120 ile 0 dBm dışındaki girdiler reddedilir; eğitim aralığı dışı ölçümlerde uyarı gösterilir."),("7. Sonuç ve sınırlılıklar","Çıktı olasılıkları kesin doğruluk garantisi değildir. Model UCI ölçüm ortamına özgüdür; başka binalarda ek ölçüm ve eğitim gerekir."),("8. Kaynakça","UCI Machine Learning Repository, Wireless Indoor Localization, https://archive.ics.uci.edu/dataset/422/wireless+indoor+localization (CC BY 4.0).")]:doc.add_heading(h,2);doc.add_paragraph(t)
    REPORTS_DIR.mkdir(parents=True,exist_ok=True);doc.save(REPORTS_DIR/"Proje_Raporu.docx")
if __name__=="__main__":main()
