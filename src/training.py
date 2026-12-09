"""Cross-validated model selection and held-out evaluation."""
import time
import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             classification_report, confusion_matrix)
from .config import FEATURES, TARGET, MODELS_DIR, RESULTS_DIR
from .preprocessing import split_dataset

def train_and_evaluate(frame):
    x_train, x_test, y_train, y_test, cleaned, unique = split_dataset(frame)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    configs = {
        "Random Forest": (RandomForestClassifier(random_state=42, class_weight="balanced"),
                          {"n_estimators": [150, 300], "max_depth": [None, 15]}),
        "SVM": (Pipeline([("scale", StandardScaler()), ("model", SVC(probability=True, random_state=42))]),
                {"model__C": [1, 10], "model__kernel": ["rbf", "linear"]}),
        "KNN": (Pipeline([("scale", StandardScaler()), ("model", KNeighborsClassifier())]),
                {"model__n_neighbors": [3, 5, 7], "model__weights": ["uniform", "distance"]})}
    searches, rows = {}, []
    for name, (estimator, params) in configs.items():
        search = GridSearchCV(estimator, params, scoring="f1_macro", cv=cv, n_jobs=-1, refit=True)
        start = time.perf_counter(); search.fit(x_train, y_train); fit_seconds = time.perf_counter()-start
        searches[name] = search
        rows.append({"model": name, "cv_macro_f1_mean": search.best_score_,
                     "cv_macro_f1_std": search.cv_results_["std_test_score"][search.best_index_],
                     "best_params": str(search.best_params_), "training_seconds": fit_seconds})
    winner = max(searches, key=lambda name: searches[name].best_score_)
    results, reports, matrix = [], None, None
    for name, search in searches.items():
        start = time.perf_counter(); pred = search.best_estimator_.predict(x_test); elapsed=time.perf_counter()-start
        metrics = {"model": name, "accuracy": accuracy_score(y_test,pred),
                   "macro_precision": precision_score(y_test,pred,average="macro",zero_division=0),
                   "macro_recall": recall_score(y_test,pred,average="macro",zero_division=0),
                   "macro_f1": f1_score(y_test,pred,average="macro",zero_division=0),
                   "cv_macro_f1_mean": search.best_score_,
                   "cv_macro_f1_std": rows[[r["model"] for r in rows].index(name)]["cv_macro_f1_std"],
                   "training_seconds": next(r["training_seconds"] for r in rows if r["model"]==name),
                   "prediction_seconds": elapsed, "best_params": search.best_params_}
        results.append(metrics)
        if name == winner:
            reports = classification_report(y_test,pred,output_dict=True,zero_division=0)
            matrix = confusion_matrix(y_test,pred,labels=[1,2,3,4]).tolist()
            best_pred = pred
    MODELS_DIR.mkdir(parents=True,exist_ok=True); RESULTS_DIR.mkdir(parents=True,exist_ok=True)
    best = searches[winner].best_estimator_
    joblib.dump(best, MODELS_DIR/"best_model.joblib")
    metadata = {"best_model":winner,"feature_order":FEATURES,"feature_min":{k:float(v) for k,v in cleaned[FEATURES].min().items()},
      "feature_max":{k:float(v) for k,v in cleaned[FEATURES].max().items()},"classes":[1,2,3,4],
      "train_samples":len(x_train),"test_samples":len(x_test),"clean_samples":len(cleaned),
      "unique_fingerprints":len(unique),"dropped_duplicate_rows":len(cleaned)-len(unique),"random_state":42}
    (MODELS_DIR/"model_metadata.json").write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding="utf-8")
    pd.DataFrame(results).to_csv(RESULTS_DIR/"model_comparison.csv",index=False)
    winner_metrics=next(r for r in results if r["model"]==winner)
    (RESULTS_DIR/"metrics.json").write_text(json.dumps({"selected_model":winner,"metrics":results,
      "selected_metrics":winner_metrics,"train_samples":len(x_train),"test_samples":len(x_test),
      "confusion_matrix":matrix,"classification_report":reports},indent=2,ensure_ascii=False),encoding="utf-8")
    pd.DataFrame(classification_report(y_test,best_pred,output_dict=True,zero_division=0)).T.to_csv(RESULTS_DIR/"classification_report.csv")
    demos=pd.concat([x_test,y_test.rename(TARGET)],axis=1).groupby(TARGET,group_keys=False).head(1)
    demos.to_csv(RESULTS_DIR/"demo_samples.csv",index=False)
    return metadata, results, (x_train,y_test)
