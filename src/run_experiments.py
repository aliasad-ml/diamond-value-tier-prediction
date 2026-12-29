"""
run_experiments.py - every experiment reported in the technical report.

Protocol (no leakage, no tuning on hidden labels):
  * all model / feature decisions use 5-fold stratified CV on train.csv
  * development.csv is a held-out check, reported but never used for fitting
  * results are appended to results/experiment_log.csv with a timestamp

Usage:  python src/run_experiments.py          (~6-8 min on a 2-core laptop)
"""
import os, sys, time, json, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, classification_report
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier

from features import DiamondCleaner, SimpleCleaner, load_xy, LABELS, FEATURE_COLS
from models import (model_zoo, hgb, svm, OrdinalThresholdEnsemble, final_ensemble, SEED)
from stress import corrupt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)
LOG = os.path.join(RES, "experiment_log.csv")

# chart palette (validated categorical slots 1-3, light surface)
C1, C2, C3, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#d9d9d9", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#eeeeee",
                     "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 150})

tr, ytr = load_xy(os.path.join(ROOT, "data", "train.csv"))
dv, ydv = load_xy(os.path.join(ROOT, "data", "development.csv"))
CV = StratifiedKFold(5, shuffle=True, random_state=SEED)
rows = []


def evaluate(exp, name, model, cleaner=DiamondCleaner, note=""):
    t = time.time()
    pipe = make_pipeline(cleaner(), model)
    cvr = cross_validate(pipe, tr, ytr, cv=CV, scoring="f1_macro", n_jobs=1)
    pipe.fit(tr, ytr)
    pred = pipe.predict(dv)
    r = dict(timestamp=datetime.now().strftime("%Y-%m-%d %H:%M"), experiment=exp, config=name,
             cv_macro_f1=round(cvr["test_score"].mean(), 4), cv_std=round(cvr["test_score"].std(), 4),
             dev_macro_f1=round(f1_score(ydv, pred, average="macro"), 4),
             dev_accuracy=round(accuracy_score(ydv, pred), 4),
             seconds=round(time.time() - t, 1), note=note)
    rows.append(r)
    print(f"[{exp}] {name:42s} CV {r['cv_macro_f1']:.4f}±{r['cv_std']:.4f}  dev {r['dev_macro_f1']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(LOG, index=False)
    return pipe, pred


# ---------------------------------------------------------------- E1 data audit
def e1_audit():
    audit = {}
    for nm, df in [("train", tr), ("development", dv)]:
        audit[nm] = {"rows": len(df), "missing": df[FEATURE_COLS].isna().sum().to_dict(),
                     "rows_with_any_missing": int(df[FEATURE_COLS].isna().any(axis=1).sum()),
                     "class_counts": df.value_band.value_counts().to_dict(),
                     "zero_dims": int(((df[["x", "y", "z"]] == 0).any(axis=1)).sum()),
                     "dims_over_15mm": int(((df[["x", "y", "z"]] > 15).any(axis=1)).sum())}
    k = (tr.carat / (tr.x * tr.y * tr.z)).replace([np.inf], np.nan)
    audit["carat_per_mm3_median"] = float(k.median())
    ok = tr.assign(vol=tr.x * tr.y * tr.z).query("vol > 0 and y < 15").dropna(subset=["carat"])
    audit["carat_volume_corr"] = float(np.corrcoef(ok.carat, ok.vol)[0, 1])
    json.dump(audit, open(os.path.join(RES, "data_audit.json"), "w"), indent=2, default=int)

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for i, (lab, col) in enumerate(zip(LABELS, [C1, C2, C3])):
        v = tr.loc[tr.value_band == lab, "carat"].dropna()
        ax[0].hist(v, bins=np.linspace(0.2, 3.6, 69), alpha=0.75, color=col, label=lab, edgecolor="white", linewidth=0.5)
    ax[0].set_xlabel("carat"); ax[0].set_ylabel("count"); ax[0].legend(frameon=False)
    ax[0].set_title("Carat separates tiers but bands overlap", fontsize=10, loc="left")
    m = tr[FEATURE_COLS].isna().sum().sort_values()
    ax[1].barh(m.index, m.values, color=C1, height=0.6)
    for j, v in enumerate(m.values):
        ax[1].text(v + 3, j, str(v), va="center", fontsize=8, color=INK2)
    ax[1].set_xlabel("missing values (train, n=5,400)")
    ax[1].set_title("Missing values per column", fontsize=10, loc="left"); ax[1].grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig1_data.png")); plt.close(fig)

    # carat vs volume identity
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    ok = tr.dropna(subset=["carat"]).query("x>0 and y<15 and z>0")
    ax.scatter(ok.x * ok.y * ok.z, ok.carat, s=4, alpha=0.4, color=C1)
    xs = np.linspace(0, 600, 10); ax.plot(xs, audit["carat_per_mm3_median"] * xs, color=C2, lw=2,
                                          label=f"carat = {audit['carat_per_mm3_median']:.5f} × x·y·z")
    ax.set_xlabel("volume x·y·z (mm³)"); ax.set_ylabel("carat"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("Weight is almost exactly volume", fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig2_carat_volume.png")); plt.close(fig)
    print("E1 audit:", json.dumps({k: audit[k] for k in ["carat_per_mm3_median", "carat_volume_corr"]}))


# ---------------------------------------------------------------- E2 model zoo
def e2_zoo():
    for name, m in model_zoo().items():
        evaluate("E2 model comparison (simple prep)", name, m, SimpleCleaner)
    for name, m in model_zoo().items():
        if name == "Majority baseline":
            continue
        evaluate("E3 model comparison (physics prep)", name, m, DiamondCleaner)


# ---------------------------------------------------------------- E4 feature ablation
def e4_ablation():
    evaluate("E4 feature ablation (HGB)", "raw + median impute", hgb(), SimpleCleaner)
    evaluate("E4 feature ablation (HGB)", "+ physics impute, no flags",
             hgb(), lambda: DiamondCleaner(add_missing_flags=False))
    evaluate("E4 feature ablation (HGB)", "+ physics impute + missing flags", hgb(), DiamondCleaner)


# ---------------------------------------------------------------- E5 ordinal vs flat
def e5_ordinal():
    bases = {"HGB": hgb, "SVM (RBF)": lambda: make_pipeline(StandardScaler(), svm()),
             "Random Forest": lambda: RandomForestClassifier(500, min_samples_leaf=2, n_jobs=-1, random_state=SEED),
             "Logistic Regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))}
    for n, b in bases.items():
        evaluate("E5 ordinal decomposition", f"{n} flat", b())
        evaluate("E5 ordinal decomposition", f"{n} + OTE (ordinal)", OrdinalThresholdEnsemble(b()))


# ---------------------------------------------------------------- E6 tuning
def e6_tuning():
    for lr, it, leaf in [(0.05, 400, 15), (0.05, 300, 31), (0.1, 200, 15), (0.03, 800, 7), (0.02, 1200, 5)]:
        evaluate("E6 HGB tuning (CV-selected)", f"lr={lr} iters={it} leaves={leaf}",
                 hgb(learning_rate=lr, max_iter=it, max_leaf_nodes=leaf))
    for C in [1, 10, 30]:
        evaluate("E6 SVM tuning (CV-selected)", f"C={C}", make_pipeline(StandardScaler(), svm(C)))


# ---------------------------------------------------------------- E7 negative results
def e7_negative():
    evaluate("E7 unsuccessful ideas", "HGB class_weight='balanced'", hgb(class_weight="balanced"),
             note="classes only mildly imbalanced; reweighting hurt")
    evaluate("E7 unsuccessful ideas", "HGB high capacity (leaves=63, lr=0.1)",
             hgb(max_leaf_nodes=63, learning_rate=0.1, max_iter=300), note="overfits noisy boundaries")
    evaluate("E7 unsuccessful ideas", "k-NN k=5 (no distance weighting)",
             make_pipeline(StandardScaler(), __import__("sklearn.neighbors", fromlist=["x"]).KNeighborsClassifier(5)),
             note="sensitive to irrelevant scaled features")


# ---------------------------------------------------------------- E8 ensembles
def e8_ensembles():
    flat = VotingClassifier([("hgb", hgb()), ("rf", RandomForestClassifier(500, min_samples_leaf=2, n_jobs=-1, random_state=SEED)),
                             ("svm", make_pipeline(StandardScaler(), svm()))], voting="soft", weights=[2, 1, 1])
    evaluate("E8 ensembles", "Soft vote of flat HGB+RF+SVM", flat)
    pipe, pred = evaluate("E8 ensembles", "Soft vote of OTE HGB+RF+SVM (FINAL)", final_ensemble())
    return pipe, pred


# ---------------------------------------------------------------- E9 robustness
def e9_stress(final_pipe):
    simple = make_pipeline(SimpleCleaner(), hgb()).fit(tr, ytr)
    physics = make_pipeline(DiamondCleaner(), hgb()).fit(tr, ytr)
    out = []
    for level in [0.0, 0.1, 0.2, 0.3]:
        scores = {"level": level}
        for nm, p in [("Simple prep + HGB", simple), ("Physics prep + HGB", physics), ("Final model", final_pipe)]:
            fs = [f1_score(ydv, p.predict(corrupt(dv, level, seed=s) if level else dv), average="macro") for s in range(3)]
            scores[nm] = round(float(np.mean(fs)), 4)
        out.append(scores); print("E9 stress", scores, flush=True)
    st = pd.DataFrame(out); st.to_csv(os.path.join(RES, "stress_test.csv"), index=False)
    for _, r in st.iterrows():
        rows.append(dict(timestamp=datetime.now().strftime("%Y-%m-%d %H:%M"), experiment="E9 robustness (corrupted dev)",
                         config=f"corruption level {r.level:.0%}", cv_macro_f1=np.nan, cv_std=np.nan,
                         dev_macro_f1=r["Final model"], dev_accuracy=np.nan, seconds=np.nan,
                         note=f"simple={r['Simple prep + HGB']}, physics={r['Physics prep + HGB']}"))
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for nm, col, mk in [("Simple prep + HGB", C2, "s"), ("Physics prep + HGB", C1, "o"), ("Final model", C3, "^")]:
        ax.plot(st.level * 100, st[nm], color=col, lw=2, marker=mk, ms=6, label=nm)
    ax.set_xlabel("extra corruption injected (%)"); ax.set_ylabel("dev Macro-F1")
    ax.set_title("Robustness to dirty data", fontsize=10, loc="left"); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig5_stress.png")); plt.close(fig)

    # sub-group: rows whose carat is missing on the clean dev set
    mc = dv.carat.isna().values
    sub = {nm: round(f1_score(ydv[mc], p.predict(dv)[mc], average="macro"), 4)
           for nm, p in [("simple", simple), ("physics", physics), ("final", final_pipe)]}
    sub["n"] = int(mc.sum()); json.dump(sub, open(os.path.join(RES, "missing_carat_subgroup.json"), "w"))
    print("E9 rows with missing carat:", sub)


# ---------------------------------------------------------------- final analysis
def final_analysis(pipe, pred):
    rep = classification_report(ydv, pred, labels=LABELS, digits=4, output_dict=True)
    json.dump(rep, open(os.path.join(RES, "dev_classification_report.json"), "w"), indent=2)
    cm = confusion_matrix(ydv, pred, labels=LABELS)
    pd.DataFrame(cm, index=[f"true {l}" for l in LABELS], columns=[f"pred {l}" for l in LABELS]).to_csv(
        os.path.join(RES, "dev_confusion_matrix.csv"))
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(cm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#257de0", "#0e3d7e"]))
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > 300 else INK, fontsize=11)
    ax.set_xticks(range(3), LABELS); ax.set_yticks(range(3), LABELS); ax.grid(False)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title("Development set confusion matrix", fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig4_confusion.png")); plt.close(fig)

    # error analysis: how far is each error from a class boundary (carat)?
    clean = pipe.steps[0][1].transform(dv)
    names = pipe.steps[0][1].feature_names_
    err = dv[pred != ydv].copy(); err["pred"] = pred[pred != ydv]
    err.to_csv(os.path.join(RES, "dev_errors.csv"), index=False)
    proba = pipe.predict_proba(dv).max(axis=1)
    conf = {"mean_conf_correct": float(proba[pred == ydv].mean()), "mean_conf_wrong": float(proba[pred != ydv].mean()),
            "share_errors_adjacent": float(np.mean([abs(LABELS.index(a) - LABELS.index(b)) == 1 for a, b in zip(err.value_band, err.pred)])),
            "share_errors_with_missing": float(err[FEATURE_COLS].isna().any(axis=1).mean()),
            "share_all_rows_with_missing": float(dv[FEATURE_COLS].isna().any(axis=1).mean()),
            "n_errors": int(len(err))}
    json.dump(conf, open(os.path.join(RES, "error_analysis.json"), "w"), indent=2)
    print("Error analysis:", conf)

    # permutation importance on the dev set (raw input columns)
    pi = permutation_importance(pipe, dv[FEATURE_COLS], ydv, scoring="f1_macro", n_repeats=5, random_state=SEED, n_jobs=1)
    imp = pd.Series(pi.importances_mean, index=FEATURE_COLS).sort_values()
    imp.to_csv(os.path.join(RES, "permutation_importance.csv"))
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    ax.barh(imp.index, imp.values, color=C1, height=0.6); ax.grid(axis="y", visible=False)
    ax.set_xlabel("drop in dev Macro-F1 when column is shuffled")
    ax.set_title("What the final model relies on", fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig6_importance.png")); plt.close(fig)


def comparison_figure():
    log = pd.DataFrame(rows)
    z = log[log.experiment.str.startswith("E3")].sort_values("cv_macro_f1")
    simple = log[log.experiment.str.startswith("E2")].set_index("config")["cv_macro_f1"]
    fin = log[log.config.str.contains("FINAL")].iloc[0]
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    yy = np.arange(len(z))
    ax.barh(yy + 0.2, [simple.get(c, np.nan) for c in z.config], height=0.38, color=GREY, label="simple preprocessing")
    ax.barh(yy - 0.2, z.cv_macro_f1, height=0.38, color=C1, label="physics-aware preprocessing")
    ax.set_yticks(yy, z.config); ax.set_xlim(0.90, 0.975); ax.grid(axis="y", visible=False)
    ax.axvline(fin.cv_macro_f1, color=C2, lw=2, ls="--", label=f"final ensemble ({fin.cv_macro_f1:.4f})")
    ax.set_xlabel("5-fold CV Macro-F1 on train (axis starts at 0.90)")
    ax.set_title("Model comparison", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig3_models.png"), bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    t0 = time.time()
    e1_audit(); e2_zoo(); e4_ablation(); e5_ordinal(); e6_tuning(); e7_negative()
    pipe, pred = e8_ensembles()
    final_analysis(pipe, pred); comparison_figure(); e9_stress(pipe)
    pd.DataFrame(rows).to_csv(LOG, index=False)
    print(f"done in {time.time() - t0:.0f}s -> {LOG}")
