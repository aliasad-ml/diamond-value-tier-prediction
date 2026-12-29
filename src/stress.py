"""
stress.py - simulate "more challenging data quality" (for the live challenge).

`corrupt(df, level)` returns a dirty copy of a feature table:
  * extra missing values in every feature column
  * messy category spelling ('very good', ' IDEAL ', 'vs2', 'Prem')
  * numbers stored as strings with commas / units ('0,71', '0.71ct')
  * impossible values (x=y=z=0, a dimension typed x10)
Labels are untouched, so we can measure how much each pipeline degrades.
"""
import numpy as np
import pandas as pd

from features import NUMERIC, CATEGORICAL

_TYPO = {"Very Good": ["very good", "VeryGood", "V.Good"], "Ideal": [" IDEAL ", "ideal"],
         "Premium": ["premium", "Prem"], "Good": ["good "], "Fair": ["FAIR"]}


def corrupt(df, level=0.15, seed=0):
    rng = np.random.default_rng(seed)
    d = df.copy()
    n = len(d)
    for c in NUMERIC + CATEGORICAL:
        d[c] = d[c].astype(object)
        d.loc[rng.random(n) < level, c] = np.nan
    # messy categories
    for i in np.where(rng.random(n) < level)[0]:
        v = d.at[d.index[i], "cut"]
        if isinstance(v, str) and v in _TYPO:
            d.at[d.index[i], "cut"] = rng.choice(_TYPO[v])
    for c in ["clarity", "color"]:
        m = (rng.random(n) < level) & d[c].notna()
        d.loc[m, c] = d.loc[m, c].astype(str).str.lower()
    # numbers as messy strings
    m = (rng.random(n) < level / 2) & d["carat"].notna()
    d.loc[m, "carat"] = d.loc[m, "carat"].map(lambda v: f"{float(v):.2f}".replace(".", ",") + "ct")
    # impossible values
    m = rng.random(n) < level / 5
    d.loc[m, ["x", "y", "z"]] = 0
    m = (rng.random(n) < level / 5) & pd.to_numeric(d["y"], errors="coerce").notna()
    d.loc[m, "y"] = pd.to_numeric(d.loc[m, "y"]) * 10
    return d
