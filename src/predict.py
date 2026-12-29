"""
predict.py - generate predictions for ANY csv with the same feature columns
(also used for the in-class live challenge file).

Usage:
    python src/predict.py --input path/to/new_file.csv --output my_predictions.csv

The output has exactly two columns: record_id,predicted_label
with labels written as Budget, Mid-range or Premium.
Dirty inputs (missing values, odd spelling, numbers stored as text,
impossible dimensions) are cleaned automatically by features.DiamondCleaner.
"""
import os, re, sys, argparse, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd
import joblib

from features import LABELS  # noqa: F401  (needed so joblib can unpickle)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_MODEL = os.path.join(ROOT, "models", "final_model.joblib")


def read_table(path):
    """Read a CSV that may use commas, semicolons or tabs as the separator."""
    with open(path, encoding="utf-8-sig") as f:
        header = f.readline()
    sep = max([",", ";", "\t"], key=header.count)
    return pd.read_csv(path, sep=sep, encoding="utf-8-sig")


def _key(name):
    """'Record ID', 'record_id' and 'RECORD-ID' all become 'recordid'."""
    return re.sub(r"[^a-z]", "", str(name).lower())


def predict_file(inp, out, model=None):
    model = model or joblib.load(DEFAULT_MODEL)
    df = read_table(inp)
    id_col = next((c for c in df.columns if _key(c) == "recordid"), None)
    if id_col is None:
        raise ValueError("input file must contain a record_id column")
    feats = df.drop(columns=[id_col] + [c for c in df.columns if _key(c) == "valueband"])
    pred = model.predict(feats)
    res = pd.DataFrame({"record_id": df[id_col].astype(str).str.strip(), "predicted_label": pred})

    # duplicates are reported, not fatal: every input row still gets a prediction
    n_dup = int(res.record_id.duplicated().sum())
    if n_dup:
        print(f"warning: {n_dup} duplicate record_id value(s) in the input")
    assert set(res.predicted_label) <= set(LABELS)
    assert len(res) == len(df)
    res.to_csv(out, index=False)
    print(f"wrote {len(res)} predictions -> {out}")
    print(res.predicted_label.value_counts().to_string())
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="predictions.csv")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    a = ap.parse_args()
    predict_file(a.input, a.output, joblib.load(a.model))
