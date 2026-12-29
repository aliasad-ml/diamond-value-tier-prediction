"""
train.py - train the FINAL model and write final_predictions.csv.

Steps
  1. fit the final pipeline on train.csv only  -> report development Macro-F1
  2. refit the SAME configuration on train + development (7,200 rows);
     no hyper-parameter is changed in this step
  3. save models/final_model.joblib and predict final_test_features.csv

Usage:  python src/train.py
"""
import os, sys, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, accuracy_score, classification_report

from features import DiamondCleaner, load_xy, LABELS
from models import final_ensemble

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def build():
    return make_pipeline(DiamondCleaner(), final_ensemble())


def main():
    tr, ytr = load_xy(os.path.join(ROOT, "data", "train.csv"))
    dv, ydv = load_xy(os.path.join(ROOT, "data", "development.csv"))

    # 1) honest development score
    pipe = build().fit(tr, ytr)
    pred = pipe.predict(dv)
    score = {"dev_macro_f1": round(f1_score(ydv, pred, average="macro"), 4),
             "dev_accuracy": round(accuracy_score(ydv, pred), 4)}
    print("Development set (model trained on train.csv only):", score)
    print(classification_report(ydv, pred, labels=LABELS, digits=4))

    # 2) refit on all labelled data
    full = pd.concat([tr, dv], ignore_index=True)
    final = build().fit(full, full["value_band"].values)
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    joblib.dump(final, os.path.join(ROOT, "models", "final_model.joblib"))
    json.dump(score, open(os.path.join(ROOT, "results", "final_dev_score.json"), "w"), indent=2)

    # 3) competition output
    from predict import predict_file
    predict_file(os.path.join(ROOT, "data", "final_test_features.csv"),
                 os.path.join(ROOT, "final_predictions.csv"), model=final)


if __name__ == "__main__":
    main()
