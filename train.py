"""Analyze data, train candidate models, and persist evaluation artifacts."""
from src.data_loader import load_dataset, save_summary
from src.training import train_and_evaluate
from src.evaluation import make_plots
from src.config import RESULTS_DIR
import json

if __name__ == "__main__":
    frame=load_dataset()
    summary=save_summary(frame,RESULTS_DIR/"dataset_summary.json")
    meta,results,_=train_and_evaluate(frame)
    metrics=json.loads((RESULTS_DIR/"metrics.json").read_text(encoding="utf-8"))
    make_plots(frame,metrics)
    print(json.dumps({"dataset":summary["shape"],"metadata":meta,"results":results},indent=2))
