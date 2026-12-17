# Random-forest classification (scikit-learn)

`rf_classify.py` trains a `RandomForestClassifier` on a labelled CSV and validates it.
It then classifies a handful of unknown samples from a second CSV.

## Run

Requires Python 3 with scikit-learn, pandas, numpy and matplotlib (Anaconda has them all).

In a Jupyter notebook, run this in a cell (or paste the whole script into a cell):

```python
%run rf_classify.py
```

If the script lives in another folder, give its path, e.g. `%run "C:/path/to/rf_classify.py"`.

From a terminal (e.g. the Anaconda Prompt):

```powershell
python rf_classify.py
```

With the default settings it takes about 2-3 minutes; most of that is the permutation test.

**Where files are read and written:**

- Output always goes to `rf_output/` inside the folder you run the code from. In Jupyter that is the notebook's folder.
  Set `OUTPUT_DIR = "."` to write the files directly into that folder.
- Input CSVs given by name are looked up in that same folder first, then next to the script.

## Settings

Everything you change lives in the **USER SETTINGS** block at the top of the script:

| Setting | Meaning |
|---|---|
| `TRAIN_CSV`, `UNKNOWN_CSV` | training file and file of samples to classify |
| `TRAIN_ID_COLUMN`, `UNKNOWN_ID_COLUMN` | column holding a sample id (`None` if there is none) |
| `RENAME_COLUMNS` | fixes missing or odd header names |
| `TARGET_COLUMN` | the class label |
| `DROP_COLUMNS` | columns never used as features, e.g. codes that give the class away |
| `FEATURE_COLUMNS` | `None` = all remaining numeric columns |
| `CLASS_ORDER` | order of classes in tables and plots (`None` = alphabetical) |
| `N_ESTIMATORS` | number of trees |
| `MAX_FEATURES` | features considered at each split |
| `MIN_SAMPLES_LEAF` | smallest number of samples allowed in a leaf |
| `MAX_DEPTH` | maximum depth of each tree |
| `CLASS_WEIGHT` | reweights classes when they are imbalanced |
| `MAX_SAMPLES` | size of the bootstrap sample drawn for each tree |
| `CV_FOLDS`, `N_BOOTSTRAP`, `N_PERMUTATIONS`, `SCORING` | validation settings |

Sample and feature counts are read from the files, so nothing about the data size needs to be entered.
The unknowns file only needs the feature columns. It may hold any number of rows.

## How the metrics are computed

1. Stratified k-fold cross-validation gives an out-of-fold prediction (class probabilities) for every training sample.
2. These predictions are resampled with replacement `N_BOOTSTRAP` times. Each metric is recomputed on every resample.
   The report shows **mean ± SD [2.5 %, 97.5 % percentile]**.

Metrics reported:

- accuracy
- precision, recall, F1 and one-vs-rest ROC-AUC per class (plus their macro averages)
- Matthews correlation coefficient (MCC), overall only: the multi-class form computed from the whole confusion matrix
  (1 = perfect, 0 = no better than chance)
- multi-class Brier score (0 = perfect, 2 = worst)
- log loss

The confusion matrix is shown as **absolute counts** and **normalised by true class**: each row sums to 1, so the diagonal is the recall.

The **macro-average ROC curve** is built the same way as the macro AUC: each class is scored against all the others (one-vs-rest), the true-positive rates of the classes are put on a common false-positive-rate grid and averaged.
The blue band is the pointwise 2.5–97.5 % range of that curve over the bootstrap resamples.

## Output (`rf_output/` in the folder you run from)

| File | Content |
|---|---|
| `1_confusion_matrix.png` | counts and row-normalised confusion matrix |
| `2_permutation_test.png` | y-scrambling: scores of models trained on shuffled labels vs. the real score, with p-value |
| `3_oob_error.png` | out-of-bag error vs. number of trees (has the forest converged?) |
| `4_validation_curves.png` | score vs. `max_features` and `min_samples_leaf` |
| `5_learning_curve.png` | training vs. cross-validation score vs. number of training samples |
| `6_roc_curves.png` | one-vs-rest ROC curve of every class (grey), their macro average (blue) with a 95 % bootstrap band, and the AUC of each class with its 95 % CI |
| `metrics_overall.csv`, `metrics_per_class.csv` | all metrics with mean, SD and CI |
| `confusion_matrix_*.csv` | both confusion matrices |
| `predictions_unknown.csv` | predicted class, runner-up, all class probabilities, and features outside the training range |

## Notes on the example data

- **`olive.csv` header:** it has one name too few. The area name in the second column has no header, so pandas calls it `Unnamed: 0`.
  `RENAME_COLUMNS` turns it into `Area_name`, the default target (9 areas).
  `Region` (1-3) and `Area` (1-9) are numeric codes of the label, so they are excluded as features.
- **`unknown_samples.csv`:** these 8 samples are synthetic. Each is an area's mean fatty-acid profile plus noise of 0.5 SD, made from:

  | Sample | Area |
  |---|---|
  | U1 | Umbria |
  | U2 | South-Apulia |
  | U3 | Inland-Sardinia |
  | U4 | West-Liguria |
  | U5 | Calabria |
  | U6 | Sicily |
  | U7 | a 50/50 blend of East- and West-Liguria (a deliberately ambiguous case) |
  | U8 | Coast-Sardinia |

- **To predict the region instead:**
  - set `TARGET_COLUMN = "Region"`
  - set `DROP_COLUMNS = ["Area_name", "Area"]`
  - set `CLASS_ORDER = None`
