"""Download the official UCI dataset and save its normalized CSV."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.data_loader import download_dataset, save_summary
from src.config import PROCESSED_DIR, RESULTS_DIR

if __name__ == "__main__":
    df=download_dataset()
    PROCESSED_DIR.mkdir(parents=True,exist_ok=True)
    df.to_csv(PROCESSED_DIR/"wifi_localization.csv",index=False)
    summary=save_summary(df,RESULTS_DIR/"dataset_summary.json")
    print(f"İndirildi: {summary['shape']} | lisans: {summary['license']}")
