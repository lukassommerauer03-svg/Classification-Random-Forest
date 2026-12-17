"""
Random-forest classification with scikit-learn
==============================================

1. Load a labelled training CSV.
2. Estimate how well a RandomForestClassifier works from out-of-fold
   predictions (stratified k-fold cross-validation). Every metric is reported
   as  mean ± SD [95 % CI]  over bootstrap resamples of those predictions.
3. Draw the diagnostic plots: confusion matrix, y-scrambling permutation
   test, OOB error vs. number of trees, validation curves, learning curve,
   ROC curves (one-vs-rest per class and macro average).
4. Fit the forest on all training samples and classify the unknown samples
   in a second CSV.

Edit the USER SETTINGS block below, then run it
    in Jupyter:     %run rf_classify.py     (or paste the whole file into a cell)
    in a terminal:  python rf_classify.py
The results are written to the folder you run it from.
Sample and feature counts are detected from the files.
"""

# ============================================================================
# USER SETTINGS - describe your data set and choose the hyperparameters here
# ============================================================================

# --- Data -------------------------------------------------------------------
# Relative file names are looked up in the folder you run the code from
# (in Jupyter: the notebook's folder), then in this script's folder.
TRAIN_CSV = "olive.csv"                # labelled training data (file name or absolute path)
UNKNOWN_CSV = "unknown_samples.csv"    # samples to classify: same feature columns, no label needed

TRAIN_ID_COLUMN = 0      # column with a sample id/name (position or header name); None if there is none
UNKNOWN_ID_COLUMN = 0

# olive.csv's header row is one name short: the area name has no header, so
# pandas calls that column "Unnamed: 0". Give it a proper name here.
# Use {} for a CSV whose header is complete.
RENAME_COLUMNS = {"Unnamed: 0": "Area_name"}

TARGET_COLUMN = "Area_name"            # the class label to predict
DROP_COLUMNS = ["Region", "Area"]      # never used as features (here: numeric codes that give the class away)
FEATURE_COLUMNS = None                 # None = every numeric column not named above; or a list of column names

# Order of the classes in tables and plots (None = alphabetical). Here the
# olive areas are grouped by region (South | Sardinia | North), so mix-ups
# within one region sit next to each other in the confusion matrix.
CLASS_ORDER = ["North-Apulia", "Calabria", "South-Apulia", "Sicily",
               "Inland-Sardinia", "Coast-Sardinia",
               "East-Liguria", "West-Liguria", "Umbria"]

# --- Random-forest hyperparameters ------------------------------------------
N_ESTIMATORS = 500          # number of trees (check the OOB-error plot: is it flat by here?)
MAX_FEATURES = "sqrt"       # features considered at each split: "sqrt", "log2", int (count), float (fraction), None (all)
MIN_SAMPLES_LEAF = 1        # smallest number of samples allowed in a leaf (larger = smoother trees)
MAX_DEPTH = None            # maximum depth of each tree (None = no limit)
CLASS_WEIGHT = "balanced"   # None, "balanced", "balanced_subsample" or a dict {class: weight}
MAX_SAMPLES = None          # bootstrap sample size per tree: None (= all n), float (fraction of n) or int (count)

# --- Validation -------------------------------------------------------------
CV_FOLDS = 5                # stratified k-fold cross-validation
N_BOOTSTRAP = 1000          # bootstrap resamples for mean ± SD and the 95 % CI
N_PERMUTATIONS = 100        # y-scrambling rounds (the smallest possible p-value is 1/(N+1))
SCORING = "accuracy"        # score for the permutation test, validation and learning curves
VALIDATION_MAX_FEATURES = None                     # values to try; None = 1 ... number of features
VALIDATION_MIN_SAMPLES_LEAF = [1, 2, 3, 5, 8, 12, 20, 30]

RANDOM_STATE = 42
N_JOBS = -1                 # CPU cores to use (-1 = all)
OUTPUT_DIR = "rf_output"    # tables and figures go to this subfolder of the folder you run the
                            # code from (in Jupyter: the notebook's folder); "." = that folder itself
SHOW_PLOTS = True           # False = only save the figures

# ============================================================================
# END OF USER SETTINGS
# ============================================================================

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

if not SHOW_PLOTS:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, log_loss, matthews_corrcoef,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     learning_curve, permutation_test_score,
                                     validation_curve)

START_TIME = time.perf_counter()
RUN_DIR = Path.cwd()             # where the code is run from (Jupyter: the notebook's folder)
try:
    SCRIPT_DIR = Path(__file__).resolve().parent
except NameError:                # code pasted into a notebook cell
    SCRIPT_DIR = RUN_DIR

# Plot colours (reference data-viz palette)
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
CV_COLOUR, TRAIN_COLOUR = "#257de0", "#f47230"     # blue = validation, orange = training
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 150,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
    "lines.linewidth": 2, "font.size": 10, "legend.frameon": False,
})


def stop(message):
    sys.exit(f"\nERROR: {message}")


def input_path(name):
    """An input file: an absolute path, else in the run folder, else in the script's folder."""
    p = Path(name)
    if p.is_absolute():
        return p
    for folder in (RUN_DIR, SCRIPT_DIR):
        if (folder / p).is_file():
            return folder / p
    stop(f"'{name}' not found in {RUN_DIR}" + ("" if SCRIPT_DIR == RUN_DIR else f" or {SCRIPT_DIR}"))


def load_table(name, id_column):
    df = pd.read_csv(input_path(name), index_col=id_column)
    return df.rename(columns=RENAME_COLUMNS)


def effective_max_features(value, n_features):
    """Number of features one split looks at, for a given max_features setting."""
    if value is None:
        return n_features
    if value == "sqrt":
        return max(1, int(np.sqrt(n_features)))
    if value == "log2":
        return max(1, int(np.log2(n_features)))
    if isinstance(value, float):
        return max(1, int(value * n_features))
    return int(value)


# ----------------------------------------------------------------------------
# 1. Training data
# ----------------------------------------------------------------------------
train = load_table(TRAIN_CSV, TRAIN_ID_COLUMN)
if TARGET_COLUMN not in train.columns:
    stop(f"target column '{TARGET_COLUMN}' not found. Columns are: {list(train.columns)}")

if FEATURE_COLUMNS is None:
    excluded = {TARGET_COLUMN, *DROP_COLUMNS}
    features = [c for c in train.columns
                if c not in excluded and pd.api.types.is_numeric_dtype(train[c])]
else:
    features = list(FEATURE_COLUMNS)
missing = [c for c in features if c not in train.columns]
if missing:
    stop(f"feature columns not in {TRAIN_CSV}: {missing}")
if not features:
    stop("no numeric feature columns found.")

n_rows = len(train)
train = train.dropna(subset=features + [TARGET_COLUMN])
X = train[features].astype(float)
labels = train[TARGET_COLUMN].astype(str)

classes = [str(c) for c in CLASS_ORDER] if CLASS_ORDER else sorted(labels.unique())
if set(classes) != set(labels.unique()):
    stop(f"CLASS_ORDER {sorted(classes)} does not match the classes in the data "
         f"{sorted(labels.unique())}.")
k = len(classes)
y = labels.map({c: i for i, c in enumerate(classes)}).to_numpy()   # classes as 0 ... k-1
class_counts = np.bincount(y, minlength=k)
if class_counts.min() < CV_FOLDS:
    stop(f"the smallest class has {class_counts.min()} samples; it needs at least "
         f"CV_FOLDS = {CV_FOLDS}. Lower CV_FOLDS or drop that class.")

out_dir = (RUN_DIR / OUTPUT_DIR).resolve()
out_dir.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)

print("=" * 78)
print(f"Training data: {TRAIN_CSV}")
print(f"  {len(train)} samples, {len(features)} features, {k} classes"
      + (f"  ({n_rows - len(train)} rows with missing values dropped)" if n_rows > len(train) else ""))
print(f"  Features: {', '.join(features)}")
print("  Samples per class:")
for c, n in zip(classes, class_counts):
    print(f"    {c:<22s}{n:>5d}")

# ----------------------------------------------------------------------------
# 2. Model and cross-validated (out-of-fold) predictions
# ----------------------------------------------------------------------------
class_weight = ({classes.index(str(c)): w for c, w in CLASS_WEIGHT.items()}
                if isinstance(CLASS_WEIGHT, dict) else CLASS_WEIGHT)
forest = RandomForestClassifier(
    n_estimators=N_ESTIMATORS, max_features=MAX_FEATURES,
    min_samples_leaf=MIN_SAMPLES_LEAF, max_depth=MAX_DEPTH,
    class_weight=class_weight, max_samples=MAX_SAMPLES, bootstrap=True,
    random_state=RANDOM_STATE, n_jobs=N_JOBS)
# For the many-fit loops (permutations, curves) run the fits in parallel
# rather than the trees inside one fit.
forest_1core = clone(forest).set_params(n_jobs=1)
cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

print(f"\nRandomForestClassifier: n_estimators={N_ESTIMATORS}, max_features={MAX_FEATURES!r}, "
      f"min_samples_leaf={MIN_SAMPLES_LEAF}, max_depth={MAX_DEPTH}, "
      f"class_weight={CLASS_WEIGHT!r}, max_samples={MAX_SAMPLES}")
print(f"\nCross-validating ({CV_FOLDS}-fold, stratified) ...")
proba_oof = cross_val_predict(forest, X, y, cv=cv, method="predict_proba")
pred_oof = proba_oof.argmax(axis=1)


# ----------------------------------------------------------------------------
# 3. Metrics, mean ± SD and 95 % CI from bootstrap resamples of the
#    out-of-fold predictions
# ----------------------------------------------------------------------------
def compute_metrics(y_true, proba):
    """Overall metrics (dict) and per-class precision/recall/F1/AUC (k x 4 array)."""
    y_pred = proba.argmax(axis=1)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(k), zero_division=0)
    auc = np.full(k, np.nan)                      # one-vs-rest AUC per class
    for i in range(k):
        is_i = y_true == i
        if 0 < is_i.sum() < len(y_true):
            auc[i] = roc_auc_score(is_i, proba[:, i])
    onehot = np.eye(k)[y_true]
    overall = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision (macro)": prec.mean(),
        "Recall (macro)": rec.mean(),
        "F1 (macro)": f1.mean(),
        # Multi-class MCC: one number from the whole k x k confusion matrix (not
        # an average of per-class values). 1 = perfect, 0 = no better than chance.
        "MCC (multi-class)": matthews_corrcoef(y_true, y_pred),
        "ROC-AUC (macro, one-vs-rest)": np.nanmean(auc),
        "Brier score (multi-class)": np.mean(np.sum((proba - onehot) ** 2, axis=1)),
        "Log loss": log_loss(y_true, proba, labels=np.arange(k)),
    }
    return overall, np.column_stack([prec, rec, f1, auc])


FPR_GRID = np.linspace(0, 1, 1001)


def macro_roc(y_true, proba):
    """Macro-average one-vs-rest ROC curve: each class's TPR on a common FPR grid, averaged."""
    tprs = []
    for i in range(k):
        is_i = y_true == i
        if 0 < is_i.sum() < len(y_true):
            fpr, tpr, _ = roc_curve(is_i, proba[:, i])
            tprs.append(np.interp(FPR_GRID, fpr, tpr))
    return np.mean(tprs, axis=0)


print(f"Bootstrapping the metrics ({N_BOOTSTRAP} resamples) ...")
rng = np.random.default_rng(RANDOM_STATE)
boot_overall, boot_class, boot_roc = [], [], []
for _ in range(N_BOOTSTRAP):
    idx = rng.integers(0, len(y), len(y))
    o, c = compute_metrics(y[idx], proba_oof[idx])
    boot_overall.append(o)
    boot_class.append(c)
    boot_roc.append(macro_roc(y[idx], proba_oof[idx]))
boot_overall = pd.DataFrame(boot_overall)
boot_class = np.array(boot_class)                 # (N_BOOTSTRAP, k, 4)
boot_roc = np.array(boot_roc)                     # (N_BOOTSTRAP, len(FPR_GRID))


def summary(samples, axis=0):
    return {"mean": np.nanmean(samples, axis=axis),
            "SD": np.nanstd(samples, axis=axis, ddof=1),
            "CI 2.5%": np.nanpercentile(samples, 2.5, axis=axis),
            "CI 97.5%": np.nanpercentile(samples, 97.5, axis=axis)}


def as_text(row):
    return f"{row['mean']:.3f} ± {row['SD']:.3f}  [{row['CI 2.5%']:.3f}, {row['CI 97.5%']:.3f}]"


overall_table = pd.DataFrame(summary(boot_overall.to_numpy()), index=boot_overall.columns)
per_class_metrics = ["Precision", "Recall", "F1", "ROC-AUC (one-vs-rest)"]
s = summary(boot_class)
per_class_table = pd.concat(
    {m: pd.DataFrame({key: val[:, j] for key, val in s.items()}, index=classes)
     for j, m in enumerate(per_class_metrics)}, axis=1)

cm_counts = confusion_matrix(y, pred_oof, labels=np.arange(k))
cm_norm = cm_counts / cm_counts.sum(axis=1, keepdims=True)
cm_counts_df = pd.DataFrame(cm_counts, index=classes, columns=classes)
cm_norm_df = pd.DataFrame(cm_norm, index=classes, columns=classes)

print("\n" + "=" * 78)
print("PERFORMANCE  (out-of-fold predictions, "
      f"mean ± SD [95 % CI] over {N_BOOTSTRAP} bootstrap resamples)")
print("=" * 78)
for name, row in overall_table.iterrows():
    print(f"  {name:<30s}{as_text(row)}")
print("  (MCC: 1 = perfect, 0 = chance level; Brier: 0 = perfect, 2 = worst; log loss: 0 = perfect)")

print("\nPer class:")
print(pd.DataFrame({m: per_class_table[m].apply(as_text, axis=1) for m in per_class_metrics}
                   ).to_string())

print("\nConfusion matrix, counts (rows = true class, columns = predicted class):")
print(cm_counts_df.to_string())
print("\nConfusion matrix, normalised by true class (each row sums to 1; diagonal = recall):")
print(cm_norm_df.round(2).to_string())

overall_table.to_csv(out_dir / "metrics_overall.csv", index_label="metric")
per_class_table.to_csv(out_dir / "metrics_per_class.csv", index_label="class")
cm_counts_df.to_csv(out_dir / "confusion_matrix_counts.csv")
cm_norm_df.to_csv(out_dir / "confusion_matrix_normalised.csv")

# ----------------------------------------------------------------------------
# 4. Graphs
# ----------------------------------------------------------------------------
figures = []


def save(fig, name):
    fig.savefig(out_dir / name, bbox_inches="tight")
    figures.append(name)


# 4a. Confusion matrix: counts and row-normalised
side = 0.55 * k + 2.5
fig, axes = plt.subplots(1, 2, figsize=(2 * side + 1.5, side))
for ax, matrix, fmt, title in [
        (axes[0], cm_counts, "d", f"Counts (out-of-fold, n = {len(y)})"),
        (axes[1], cm_norm, ".2f", "Normalised by true class (row sums = 1)")]:
    im = ax.imshow(matrix, cmap=SEQ_BLUE, vmin=0)
    ax.grid(False)
    for i in range(k):
        for j in range(k):
            v = matrix[i, j]
            text = "0" if v == 0 else ("<0.01" if fmt == ".2f" and v < 0.005 else format(v, fmt))
            colour = "white" if v > 0.55 * matrix.max() else (INK if v > 0 else AXIS)
            ax.text(j, i, text, ha="center", va="center", color=colour, fontsize=9)
    ax.set_xticks(range(k), classes, rotation=45, ha="right")
    ax.set_yticks(range(k), classes)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).outline.set_visible(False)
fig.suptitle("Confusion matrix: which classes get mixed up?", fontweight="bold")
fig.tight_layout()
save(fig, "1_confusion_matrix.png")

# 4b. Permutation test (y-scrambling)
print(f"\nPermutation test ({N_PERMUTATIONS} y-scrambled models x {CV_FOLDS} folds) ...")
real_score, perm_scores, p_value = permutation_test_score(
    forest_1core, X, y, cv=cv, n_permutations=N_PERMUTATIONS, scoring=SCORING,
    random_state=RANDOM_STATE, n_jobs=N_JOBS)
print(f"  real {SCORING} = {real_score:.3f}; scrambled: {perm_scores.mean():.3f} ± "
      f"{perm_scores.std(ddof=1):.3f} (max {perm_scores.max():.3f}); p = {p_value:.4f}")

fig, ax = plt.subplots(figsize=(7, 4))
lo_score, hi_score = min(perm_scores.min(), real_score), max(perm_scores.max(), real_score)
score_in_0_1 = 0 <= lo_score and hi_score <= 1
edges = np.linspace(0, 1, 81) if score_in_0_1 else np.linspace(lo_score, hi_score, 60)
ax.hist(perm_scores, bins=edges, color=CV_COLOUR, edgecolor="white", linewidth=1,
        label=f"Scrambled labels ({N_PERMUTATIONS} models)")
ax.axvline(real_score, color=TRAIN_COLOUR, linewidth=2, label="Real labels")
ax.set_ylim(top=ax.get_ylim()[1] * 1.35)            # headroom for the legend
ax.annotate(f"real score = {real_score:.3f}\np = {p_value:.4f}", xy=(real_score, 0.92),
            xycoords=("data", "axes fraction"), xytext=(-8, 0), textcoords="offset points",
            ha="right", va="top", color=INK)
if score_in_0_1:
    ax.set_xlim(0, 1.02)
ax.set_xlabel(f"Cross-validated {SCORING}")
ax.set_ylabel("Number of models")
ax.set_title("Permutation test: real score vs. models trained on scrambled labels")
ax.legend(loc="upper left")
fig.tight_layout()
save(fig, "2_permutation_test.png")

# 4c. OOB error vs. number of trees
print("OOB error vs. number of trees ...")
tree_counts = np.unique(np.linspace(20, max(2 * N_ESTIMATORS, 200), 30).astype(int))
oob_forest = clone(forest).set_params(warm_start=True, oob_score=True)
oob_error = []
with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)        # "some inputs have no OOB score" for few trees
    for n_trees in tree_counts:
        oob_forest.set_params(n_estimators=int(n_trees)).fit(X, y)
        oob_error.append(1 - oob_forest.oob_score_)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(tree_counts, oob_error, color=CV_COLOUR, marker="o", markersize=4)
ax.axvline(N_ESTIMATORS, color=INK_2, linestyle="--", linewidth=1)
ax.annotate(f"n_estimators = {N_ESTIMATORS}", xy=(N_ESTIMATORS, 0.95),
            xycoords=("data", "axes fraction"), xytext=(5, 0), textcoords="offset points",
            color=INK_2, va="top")
ax.set_xlabel("Number of trees (n_estimators)")
ax.set_ylabel("OOB error (1 - accuracy)")
ax.set_ylim(bottom=0)
ax.set_title("OOB error vs. number of trees: has the forest converged?")
fig.tight_layout()
save(fig, "3_oob_error.png")


def plot_curve(ax, x, train_scores, cv_scores, xlabel):
    for scores, colour, label in [(train_scores, TRAIN_COLOUR, "Training score"),
                                  (cv_scores, CV_COLOUR, "Cross-validation score")]:
        mean, sd = np.nanmean(scores, axis=1), np.nanstd(scores, axis=1)
        ax.plot(x, mean, color=colour, marker="o", markersize=5, label=label)
        ax.fill_between(x, mean - sd, mean + sd, color=colour, alpha=0.15, linewidth=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f"{SCORING} (mean ± SD over folds)")


# 4d. Validation curves
n_features = len(features)
mf_range = (list(VALIDATION_MAX_FEATURES) if VALIDATION_MAX_FEATURES else
            sorted({int(v) for v in np.linspace(1, n_features, min(n_features, 10)).round()}))
msl_range = list(VALIDATION_MIN_SAMPLES_LEAF)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, param, values, current in [
        (axes[0], "max_features", mf_range, effective_max_features(MAX_FEATURES, n_features)),
        (axes[1], "min_samples_leaf", msl_range, MIN_SAMPLES_LEAF)]:
    print(f"Validation curve for {param} {values} ...")
    tr, va = validation_curve(forest_1core, X, y, param_name=param, param_range=values,
                              cv=cv, scoring=SCORING, n_jobs=N_JOBS)
    plot_curve(ax, values, tr, va, param)
    ax.axvline(current, color=INK_2, linestyle="--", linewidth=1)
    ax.annotate(f"current = {current}", xy=(current, 0.03), xycoords=("data", "axes fraction"),
                xytext=(5, 0), textcoords="offset points", color=INK_2)
    ax.set_title(f"Score vs. {param}")
axes[0].legend(loc="lower right")
axes[1].set_ylabel("")
fig.suptitle("Validation curves: is performance stable over a range?", fontweight="bold")
fig.tight_layout()
save(fig, "4_validation_curves.png")

# 4e. Learning curve
print("Learning curve ...")
sizes, tr, va = learning_curve(forest_1core, X, y, cv=cv, scoring=SCORING,
                               train_sizes=np.linspace(0.1, 1.0, 10), shuffle=True,
                               random_state=RANDOM_STATE, n_jobs=N_JOBS)
fig, ax = plt.subplots(figsize=(7, 4.2))
plot_curve(ax, sizes, tr, va, "Number of training samples")
ax.legend(loc="lower right")
ax.set_title("Learning curve: training vs. cross-validation score")
fig.tight_layout()
save(fig, "5_learning_curve.png")

# 4f. ROC curves: each class vs. the rest, their macro average, and AUC per class
auc_macro = overall_table.loc["ROC-AUC (macro, one-vs-rest)"]
auc_class = per_class_table["ROC-AUC (one-vs-rest)"]
band_lo, band_hi = np.percentile(boot_roc, [2.5, 97.5], axis=0)   # pointwise 95 % band
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.5, max(5.2, 0.32 * k + 2)),
                              gridspec_kw={"width_ratios": [1.1, 1]})
ax.plot(np.r_[0, FPR_GRID], np.r_[0, macro_roc(y, proba_oof)], color=CV_COLOUR, zorder=4,
        label=f"Macro average\nAUC = {auc_macro['mean']:.3f} ± {auc_macro['SD']:.3f}\n"
              f"95 % CI [{auc_macro['CI 2.5%']:.3f}, {auc_macro['CI 97.5%']:.3f}]")
ax.fill_between(FPR_GRID, band_lo, band_hi, color=CV_COLOUR, alpha=0.2, linewidth=0, zorder=3,
                label="95 % bootstrap band")
for i in range(k):
    fpr, tpr, _ = roc_curve(y == i, proba_oof[:, i])
    ax.plot(fpr, tpr, color=AXIS, linewidth=1, zorder=2,
            label=f"Each class vs. rest ({k} curves)" if i == 0 else None)
ax.plot([0, 1], [0, 1], color=INK_2, linestyle="--", linewidth=1, zorder=1,
        label="Chance (AUC = 0.5)")
ax.set_aspect("equal")
ax.set_xlabel("False positive rate (1 - specificity)")
ax.set_ylabel("True positive rate (recall)")
ax.set_title("ROC curves, one-vs-rest")
ax.legend(loc="lower right")

y_pos = np.arange(k)
ax2.errorbar(auc_class["mean"], y_pos, fmt="o", color=CV_COLOUR, markersize=7,
             elinewidth=2, capsize=0,
             xerr=[auc_class["mean"] - auc_class["CI 2.5%"],
                   auc_class["CI 97.5%"] - auc_class["mean"]])
ax2.axvline(auc_macro["mean"], color=INK_2, linestyle="--", linewidth=1)
span = 1 - auc_class["CI 2.5%"].min()
ax2.set_xlim(1 - 1.1 * span - 0.001, 1 + 0.05 * span + 0.0005)
ax2.ticklabel_format(axis="x", useOffset=False)
ax2.set_yticks(y_pos, classes)
ax2.invert_yaxis()
ax2.yaxis.grid(False)
ax2.set_xlabel("ROC-AUC, one-vs-rest (bootstrap mean and 95 % CI)")
ax2.set_title(f"AUC per class (dashed: macro average {auc_macro['mean']:.3f})")
fig.suptitle("ROC curves (out-of-fold): how well is each class ranked above the rest?",
             fontweight="bold")
fig.tight_layout()
save(fig, "6_roc_curves.png")

# ----------------------------------------------------------------------------
# 5. Final model on all training data -> classify the unknown samples
# ----------------------------------------------------------------------------
final_forest = clone(forest).set_params(oob_score=True).fit(X, y)

unknown = load_table(UNKNOWN_CSV, UNKNOWN_ID_COLUMN)
missing = [c for c in features if c not in unknown.columns]
if missing:
    stop(f"{UNKNOWN_CSV} lacks the feature columns {missing}.")
X_new = unknown[features].astype(float)
if X_new.isna().any().any():
    stop(f"{UNKNOWN_CSV} has missing values in rows {list(X_new.index[X_new.isna().any(axis=1)])}.")

proba_new = final_forest.predict_proba(X_new)
order = np.argsort(-proba_new, axis=1)
lo, hi = X.min(), X.max()
outside = [", ".join(f for f in features if not lo[f] <= row[f] <= hi[f]) or "-"
           for _, row in X_new.iterrows()]
predictions = pd.DataFrame({
    "predicted class": [classes[i] for i in order[:, 0]],
    "probability": proba_new[np.arange(len(X_new)), order[:, 0]].round(3),
    "runner-up": [classes[i] for i in order[:, 1]] if k > 1 else "-",
    "p(runner-up)": proba_new[np.arange(len(X_new)), order[:, 1]].round(3) if k > 1 else np.nan,
    "outside training range": outside,
}, index=X_new.index)
proba_df = pd.DataFrame(proba_new.round(3), index=X_new.index, columns=classes)
pd.concat([predictions, proba_df.add_prefix("p_")], axis=1).to_csv(
    out_dir / "predictions_unknown.csv")

print("\n" + "=" * 78)
print(f"CLASSIFICATION OF UNKNOWN SAMPLES ({len(X_new)} from {UNKNOWN_CSV})")
print("=" * 78)
print(f"Final forest trained on all {len(y)} samples; OOB accuracy = {final_forest.oob_score_:.3f}\n")
print(predictions.to_string())
print("\nClass probabilities (share of tree votes):")
print(proba_df.to_string())
if any(o != "-" for o in outside):
    print("\nNote: features outside the training range cannot be extrapolated by a random "
          "forest; treat those predictions with care.")

print(f"\nTables and figures saved in: {out_dir}")
for name in figures:
    print(f"  {name}")
print(f"Finished in {time.perf_counter() - START_TIME:.0f} s")
if SHOW_PLOTS:
    plt.show()
