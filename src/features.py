"""
features.py - robust data cleaning and feature engineering for
"The Unseen Market Challenge" (diamond value-tier classification).

Design goal: the same code must work on train/dev/test AND on the
instructor's "more challenging data quality" live-challenge file, so
every step is defensive (bad strings, typos, zeros, impossible values,
missing columns, different column-name casing).

All statistics used for imputation (carat-per-volume ratio, medians,
modes) are learned in `DiamondCleaner.fit` on TRAINING data only and
then reused unchanged on any new file (no leakage).
"""
import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

NUMERIC = ["carat", "depth", "table", "x", "y", "z"]
CATEGORICAL = ["cut", "color", "clarity"]
FEATURE_COLS = NUMERIC + CATEGORICAL
LABELS = ["Budget", "Mid-range", "Premium"]

# Ordered grades (worst -> best). Ordinal codes encode domain knowledge.
CUT_ORDER = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
COLOR_ORDER = ["J", "I", "H", "G", "F", "E", "D"]
CLARITY_ORDER = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]

# Plausible physical ranges (from the ggplot2 Diamonds domain, widened).
VALID_RANGE = {"carat": (0.1, 6.0), "depth": (40, 80), "table": (40, 80),
               "x": (2.0, 12.0), "y": (2.0, 12.0), "z": (1.0, 8.0)}


def _norm_text(s):
    """lower-case, keep only letters/digits -> 'Very  good ' -> 'verygood'."""
    if pd.isna(s):
        return np.nan
    t = re.sub(r"[^a-z0-9]", "", str(s).lower())
    return t if t else np.nan


_CUT_MAP = {"fair": "Fair", "good": "Good", "verygood": "Very Good",
            "vgood": "Very Good", "vg": "Very Good", "premium": "Premium",
            "prem": "Premium", "ideal": "Ideal"}
_COLOR_MAP = {c.lower(): c for c in COLOR_ORDER}
_CLARITY_MAP = {c.lower(): c for c in CLARITY_ORDER}
_CLARITY_MAP.update({"i1": "I1", "if": "IF", "fl": "IF"})


# Other header spellings that mean the same column (after lower-casing).
_COLUMN_ALIASES = {"colour": "color", "xmm": "x", "ymm": "y", "zmm": "z",
                   "x_mm": "x", "y_mm": "y", "z_mm": "z"}


def clean_category(series, mapping):
    out = series.map(_norm_text).map(mapping)
    return out  # anything unrecognised becomes NaN and is imputed later


def clean_numeric(series):
    """Coerce messy numeric strings: '0,71', ' 0.71ct', '61.5%', 'N/A'."""
    if series.dtype.kind in "if":
        return series.astype(float)
    s = series.astype(str).str.strip().str.replace(",", ".", regex=False)
    s = s.str.extract(r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")[0]
    return pd.to_numeric(s, errors="coerce")


def standardise_frame(df):
    """Fix column names / types / category spelling; mark impossible values NaN."""
    df = df.copy()
    df.columns = [re.sub(r"[^a-z_]", "", str(c).strip().lower()) for c in df.columns]
    df = df.rename(columns={a: c for a, c in _COLUMN_ALIASES.items()
                            if a in df.columns and c not in df.columns})
    for c in FEATURE_COLS:
        if c not in df.columns:
            df[c] = np.nan
    for c in NUMERIC:
        df[c] = clean_numeric(df[c])
    df["cut"] = clean_category(df["cut"], _CUT_MAP)
    # 'G color' / 'Colour G' -> 'G' (only text cells; NaN stays NaN)
    color = df["color"].map(lambda v: re.sub(r"(?i)colou?r", "", v) if isinstance(v, str) else v)
    df["color"] = clean_category(color, _COLOR_MAP)
    df["clarity"] = clean_category(df["clarity"], _CLARITY_MAP)
    # physically impossible values -> missing (e.g. x=y=z=0, y=31.8 typo)
    for c, (lo, hi) in VALID_RANGE.items():
        bad = (df[c] < lo) | (df[c] > hi)
        df.loc[bad, c] = np.nan
    return df


class DiamondCleaner(BaseEstimator, TransformerMixin):
    """Physics-aware imputation + feature engineering.

    Key idea: a diamond's weight is proportional to its volume
    (carat ~ k * x*y*z, k ~ 0.0061 for round brilliants), and depth% =
    2z/(x+y)*100. These identities let us recover most missing carat /
    dimension / depth values far more accurately than a median.
    """

    def __init__(self, add_missing_flags=True, physics_impute=True):
        self.add_missing_flags = add_missing_flags
        self.physics_impute = physics_impute

    # ---------- fitting (training data only) ----------
    def fit(self, X, y=None):
        df = standardise_frame(X)
        vol = df.x * df.y * df.z
        ratio = (df.carat / vol).replace([np.inf, -np.inf], np.nan)
        self.k_ = float(ratio.median())                         # carat per mm^3
        self.medians_ = {c: float(df[c].median()) for c in NUMERIC}
        self.modes_ = {c: df[c].mode().iloc[0] for c in CATEGORICAL}
        # median dimension ratio y/x and z/x for rebuilding single dims
        self.yx_ = float((df.y / df.x).median())
        self.zx_ = float((df.z / df.x).median())
        return self

    # ---------- transform (any file) ----------
    def transform(self, X):
        df = standardise_frame(X)
        miss = df[FEATURE_COLS].isna()
        if self.physics_impute:
            df = self._physics_impute(df)
        # whatever is still missing -> training median / mode
        for c in NUMERIC:
            df[c] = df[c].fillna(self.medians_[c])
        for c in CATEGORICAL:
            df[c] = df[c].fillna(self.modes_[c])

        out = pd.DataFrame(index=df.index)
        out["carat"] = df.carat
        out["log_carat"] = np.log(df.carat)
        out["x"], out["y"], out["z"] = df.x, df.y, df.z
        out["volume"] = df.x * df.y * df.z
        out["depth"], out["table"] = df.depth, df.table
        out["cut_ord"] = df.cut.map({v: i for i, v in enumerate(CUT_ORDER)}).astype(float)
        out["color_ord"] = df.color.map({v: i for i, v in enumerate(COLOR_ORDER)}).astype(float)
        out["clarity_ord"] = df.clarity.map({v: i for i, v in enumerate(CLARITY_ORDER)}).astype(float)
        # a simple "quality score": colour and clarity drive price per carat
        out["quality"] = out.color_ord + out.clarity_ord
        out["logc_x_quality"] = out.log_carat * out.quality
        if self.add_missing_flags:
            for c in ["carat", "cut", "clarity"]:
                out[f"miss_{c}"] = miss[c].astype(float).values
        self.feature_names_ = list(out.columns)
        return out.values.astype(float)

    def _physics_impute(self, df):
        k = self.k_
        # 1) rebuild a single missing dimension
        df["x"] = df.x.fillna(df.y / self.yx_)
        df["y"] = df.y.fillna(df.x * self.yx_)
        zd = df.depth / 100 * (df.x + df.y) / 2          # z from depth%
        df["z"] = df.z.fillna(zd).fillna(df.x * self.zx_)
        # 2) carat from volume
        vol = df.x * df.y * df.z
        df["carat"] = df.carat.fillna(k * vol)
        # 3) dimensions from carat if all dims were missing
        side = np.cbrt(df.carat / (k * self.yx_ * self.zx_))
        df["x"] = df.x.fillna(side)
        df["y"] = df.y.fillna(side * self.yx_)
        df["z"] = df.z.fillna(side * self.zx_)
        # 4) depth% from dims
        df["depth"] = df.depth.fillna(2 * df.z / (df.x + df.y) * 100)
        return df

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_)


class SimpleCleaner(DiamondCleaner):
    """Baseline preprocessing: median/mode imputation only, no physics, no flags,
    no engineered features (used in ablation experiments)."""

    def __init__(self):
        super().__init__(add_missing_flags=False, physics_impute=False)

    def transform(self, X):
        full = super().transform(X)
        keep = ["carat", "x", "y", "z", "depth", "table", "cut_ord", "color_ord", "clarity_ord"]
        idx = [self.feature_names_.index(k) for k in keep]
        self.feature_names_ = keep
        return full[:, idx]


def load_xy(path):
    df = pd.read_csv(path)
    y = df["value_band"].values if "value_band" in df.columns else None
    return df, y
