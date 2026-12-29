"""
models.py - model zoo + our custom Ordinal Threshold Ensemble (OTE).

The value tiers are ORDERED (Budget < Mid-range < Premium) because they are
cut-points on one hidden variable: price. A flat multiclass model ignores
that order. OTE follows the Frank & Hall (2001) ordinal decomposition:

    model A learns P(tier > Budget)      i.e. price >= $1,500
    model B learns P(tier > Mid-range)   i.e. price >= $5,000

    P(Budget)    = 1 - P_A
    P(Mid-range) = P_A - P_B   (clipped at 0)
    P(Premium)   = P_B

Each binary sub-problem has a single, clean price threshold, which is easier
to learn than the 3-way boundary. Any sklearn classifier can be the base.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier,
                              GradientBoostingClassifier, VotingClassifier)
from sklearn.dummy import DummyClassifier
from sklearn.calibration import CalibratedClassifierCV

from features import LABELS

SEED = 42


class OrdinalThresholdEnsemble(ClassifierMixin, BaseEstimator):
    def __init__(self, base_estimator=None, order=tuple(LABELS)):
        self.base_estimator = base_estimator
        self.order = order

    def fit(self, X, y):
        y = np.asarray(y)
        if set(np.unique(y)) <= set(self.order):
            rank = np.array([self.order.index(v) for v in y])
            self.classes_ = np.array(self.order)
        else:  # already integer-encoded (e.g. inside VotingClassifier);
            # LabelEncoder sorts alphabetically, which equals the price order here
            self.classes_ = np.unique(y)
            rank = np.searchsorted(self.classes_, y)
        self.models_ = []
        for k in range(len(self.classes_) - 1):            # k = 0,1
            m = clone(self.base_estimator)
            m.fit(X, (rank > k).astype(int))
            self.models_.append(m)
        return self

    def predict_proba(self, X):
        p_gt = np.column_stack([m.predict_proba(X)[:, 1] for m in self.models_])
        # enforce monotonicity P(>Budget) >= P(>Mid)
        p_gt[:, 1] = np.minimum(p_gt[:, 1], p_gt[:, 0])
        p = np.column_stack([1 - p_gt[:, 0], p_gt[:, 0] - p_gt[:, 1], p_gt[:, 1]])
        p = np.clip(p, 0, 1)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def svm(C=10):
    # probability estimates via Platt scaling (replaces deprecated probability=True)
    return CalibratedClassifierCV(SVC(C=C, gamma="scale", random_state=SEED), method="sigmoid", cv=5, ensemble=False)


def hgb(**kw):
    params = dict(learning_rate=0.03, max_iter=800, max_leaf_nodes=7,
                  l2_regularization=1.0, early_stopping=False, random_state=SEED)
    params.update(kw)
    return HistGradientBoostingClassifier(**params)


def model_zoo():
    """Candidate models compared in Experiment 2 (all default-ish settings)."""
    return {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)),
        "k-NN (k=15)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15, weights="distance")),
        "SVM (RBF)": make_pipeline(StandardScaler(), svm()),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=5, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=500, min_samples_leaf=2, n_jobs=-1, random_state=SEED),
        "Extra Trees": ExtraTreesClassifier(n_estimators=500, min_samples_leaf=2, n_jobs=-1, random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, random_state=SEED),
        "Hist Gradient Boosting": hgb(),
    }


def final_ensemble():
    """Final model: soft-voting ensemble of three ordinal (OTE) members with
    different inductive biases (boosted trees, bagged trees, kernel SVM)."""
    return VotingClassifier(
        estimators=[
            ("ote_hgb", OrdinalThresholdEnsemble(hgb())),
            ("ote_rf", OrdinalThresholdEnsemble(RandomForestClassifier(
                n_estimators=500, min_samples_leaf=2, n_jobs=-1, random_state=SEED))),
            ("ote_svm", OrdinalThresholdEnsemble(make_pipeline(
                StandardScaler(), svm()))),
        ],
        voting="soft", weights=[2, 1, 1])
