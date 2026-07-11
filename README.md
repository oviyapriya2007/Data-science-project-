# College Mess Food Review — Predictive Analytics & ML Pipeline

A supervised machine learning system for **binary classification of student repeat-consumption intent** based on structured mess (cafeteria) feedback. The pipeline ingests multi-modal survey data — ordinal ratings, categorical meal metadata, and NLP-derived sentiment features — and trains an ensemble **Random Forest** model to predict whether a student would eat a given dish again.

The end-to-end workflow is implemented in `ml_model.ipynb` and produces serialized model artifacts, evaluation reports, diagnostic visualizations, and Tableau-ready exports for operational analytics.

---

## Problem Statement

College mess operations receive high-volume, heterogeneous feedback daily. Manual review of 1,000+ responses does not scale, and qualitative complaints are difficult to aggregate into actionable KPIs.

This project formalizes the decision problem as:

> **Given a student's ratings and sentiment signals for a meal, predict `P(repeat = Yes | features)`**

The positive class (`Yes = 1`) represents retained patronage intent; the negative class (`No = 0`) represents churn risk at the dish/session level. The model enables **proactive intervention** — flagging low-repeat-probability meals before negative sentiment compounds across the student population.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        DATA INGESTION LAYER                             │
│  FINAL_MESS_REVIEW.xlsx  →  pandas DataFrame  (1,465 × 19)             │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼──────────────────────────────────────┐
│                     FEATURE ENGINEERING LAYER                           │
│  • Target encoding (Yes/No → {1, 0})                                    │
│  • Median imputation (ordinal ratings)                                    │
│  • Zero-imputation (polarity score → neutral baseline)                    │
│  • One-hot encoding (meal type, drop_first=True)                          │
│  • Row filtering (ambiguous target labels removed)                        │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼──────────────────────────────────────┐
│                      MODEL TRAINING LAYER                                 │
│  Stratified 80/20 split  →  RandomForestClassifier (100 estimators)    │
│  • Bootstrap aggregating (bagging) over decision trees                    │
│  • Gini impurity-based splits (max_depth=10)                              │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   │
          ┌────────────────────────┼────────────────────────┐
          ▼                        ▼                        ▼
   ┌─────────────┐        ┌──────────────┐        ┌─────────────────┐
   │ Evaluation  │        │ Inference    │        │ BI / Reporting  │
   │ Metrics +   │        │ .pkl model + │        │ Tableau CSV     │
   │ Confusion   │        │ predict_     │        │ exports + PNG   │
   │ Matrix      │        │ new_feedback │        │ visualizations  │
   └─────────────┘        └──────────────┘        └─────────────────┘
```

---

## Repository Layout

```
ds project/
├── ml_model.ipynb                  # End-to-end ML pipeline (notebook)
├── data/
│   ├── FINAL_MESS_REVIEW.xlsx      # Source dataset (raw survey export)
│   ├── ml_results_for_tableau.csv  # Test-set inference results (BI layer)
│   ├── feature_importance_tableau.csv
│   └── metrics_tableau.csv
├── models/
│   ├── random_forest_model.pkl     # Serialized estimator (Python pickle)
│   ├── model_metrics.csv           # Hold-out evaluation metrics
│   ├── feature_importance.csv      # Mean decrease in impurity (MDI) rankings
│   └── test_predictions.csv        # y_true, y_pred, P(class) on test split
├── visualizations/
│   ├── feature_importance.png      # MDI bar plot
│   ├── confusion_matrix.png        # 2×2 classification heatmap
│   ├── roc_curve.png               # TPR vs FPR + AUC annotation
│   ├── actual_vs_predicted.png     # Label distribution comparison
│   └── performance_metrics.png     # Multi-metric bar chart
└── .venv/                          # Python 3.10.7 isolated environment
```

---

## Dataset Specification

**Source:** `data/FINAL_MESS_REVIEW.xlsx`  
**Format:** Excel workbook, loaded via `pd.read_excel()` (requires `openpyxl`)

| Attribute | Value |
|-----------|-------|
| Total observations (`n`) | 1,465 |
| Feature columns (`p`) | 19 |
| Temporal coverage | Dec 2025+ (inferred from earliest records) |
| Missingness (features) | Negligible on rating columns; 5 nulls in `Specific complaints`, 7 in `How often do you eat in the mess?` |
| Class imbalance (modeling subset) | 59.3% positive / 40.7% negative (moderate imbalance) |

### Schema

| Column | Dtype | Role | Description |
|--------|-------|------|-------------|
| `Date of feedback` | `datetime64[ns]` | Metadata | Submission timestamp |
| `Main Meals of the Day` | `object` | **Feature** (categorical) | Meal session: Breakfast / Lunch / Dinner |
| `Which food item are you reviewing?` | `object` | Metadata | Dish identifier (not used in current model) |
| `Taste Rating (1-5)` | `int64` | **Feature** | Ordinal palatability score |
| `Quantity Rating (1-5)` | `int64` | **Feature** | Portion adequacy score |
| `Temperature Rating (1-5)` | `int64` | **Feature** | Serving temperature score |
| `Hygiene Rating (1-5)` | `int64` | **Feature** | Cleanliness perception score |
| `Satisfaction Rating (1-5)` | `int64` | **Feature** | Holistic satisfaction score |
| `Overall rating of the food (1-5)` | `int64` | Excluded | Composite rating — omitted to reduce target leakage |
| `What did you like?` | `object` | NLP source | Unstructured positive text |
| `What issues did you face?` | `object` | NLP source | Unstructured negative text |
| `Specific complaints` | `object` | Metadata | Multi-label complaint tags |
| `Would you eat this again?` | `object` | **Target (y)** | Repeat-intent label |
| `Suggestions for improvement` | `object` | Metadata | Qualitative improvement requests |
| `How often do you eat in the mess?` | `object` | Metadata | Usage frequency segment |
| `Dietary preference (...)` | `object` | Metadata | Menu preference signal |
| `Sentiment Analysis` | `object` | Metadata | Pre-computed sentiment class |
| `Complaint Category` | `object` | Metadata | Taxonomy label (Taste, Satisfaction, etc.) |
| `Polarity Score` | `float64` | **Feature** | Continuous sentiment polarity ∈ [-1, 1] |

### Target Variable Engineering

Raw target distribution (full dataset, `n = 1,465`):

| Label | Count | % |
|-------|-------|---|
| Yes | 707 | 48.3% |
| No | 485 | 33.1% |
| Maybe | 127 | 8.7% |
| No response | 107 | 7.3% |
| Mislabeled complaint strings | 39 | 2.7% |

**Encoding policy:**

```python
data['Target'] = data['Would you eat this again?'].map({'Yes': 1, 'No': 0})
```

- **Included:** Unambiguous binary labels only (`n = 1,192`)
- **Excluded:** `Maybe`, `No response`, and rows where complaint categories were erroneously stored in the target field (`n = 273`, 18.6% attrition)

Final class distribution in modeling set:

| Class | Label | Count | Proportion |
|-------|-------|-------|------------|
| 0 | No | 485 | 40.69% |
| 1 | Yes | 707 | 59.31% |

---

## Feature Engineering Pipeline

### Selected Predictors (`d = 8` post-encoding)

| # | Feature | Encoding | Rationale |
|---|---------|----------|-----------|
| 1 | `Taste Rating (1-5)` | Ordinal → numeric | Direct quality signal |
| 2 | `Quantity Rating (1-5)` | Ordinal → numeric | Portion adequacy |
| 3 | `Temperature Rating (1-5)` | Ordinal → numeric | Service/process quality proxy |
| 4 | `Hygiene Rating (1-5)` | Ordinal → numeric | Safety & cleanliness perception |
| 5 | `Satisfaction Rating (1-5)` | Ordinal → numeric | Holistic experience aggregator |
| 6 | `Polarity Score` | Continuous | NLP-derived sentiment embedding |
| 7 | `Main Meals of the Day_Lunch` | Binary (OHE) | Session-specific bias capture |
| 8 | `Main Meals of the Day_Dinner` | Binary (OHE) | Reference category: Breakfast |

### Preprocessing Operations

| Step | Method | Parameters |
|------|--------|------------|
| Rating imputation | Column-wise median | Applied per rating column if null |
| Polarity imputation | Constant fill | `0.0` (neutral sentiment prior) |
| Categorical encoding | `pd.get_dummies()` | `drop_first=True` to avoid dummy variable trap |
| Target filtering | Boolean mask | `y.notnull()` — retains 1,192 / 1,465 rows |

**Design decisions:**

- `Overall rating of the food` is **intentionally excluded** — it is highly collinear with component ratings and risks label leakage into the target.
- Free-text fields are not tokenized in v1; only the pre-computed `Polarity Score` is used, reducing pipeline complexity while retaining NLP signal.
- No feature scaling is applied — tree-based models are invariant to monotonic transformations.

---

## Model Specification

### Algorithm

**`sklearn.ensemble.RandomForestClassifier`** — an ensemble of `B = 100` decorrelated decision trees trained via bootstrap aggregating (bagging). Each tree partitions the feature space using greedy splits that minimize Gini impurity. Final predictions are obtained by majority vote (classification) across trees.

### Hyperparameter Configuration

| Parameter | Value | Effect |
|-----------|-------|--------|
| `n_estimators` | 100 | Ensemble size; balances variance reduction vs. compute |
| `max_depth` | 10 | Caps tree depth to limit overfitting |
| `min_samples_split` | 5 | Minimum observations required to split an internal node |
| `min_samples_leaf` | 2 | Minimum observations per terminal node |
| `random_state` | 42 | Reproducible bootstrap sampling and split selection |
| `n_jobs` | -1 | Parallel tree construction across all CPU cores |

### Data Partitioning

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```

| Split | Samples | Class 0 (No) | Class 1 (Yes) |
|-------|---------|--------------|---------------|
| Train | 953 (80.0%) | 388 (40.7%) | 565 (59.3%) |
| Test | 239 (20.0%) | 97 (40.6%) | 142 (59.4%) |

Stratified sampling preserves the original class prior across partitions, critical given the 59:41 imbalance ratio.

---

## Results & Model Performance

### Hold-Out Test Set Metrics (`n_test = 239`)

| Metric | Value | Interpretation |
|--------|-------|----------------|
| Training Accuracy | 0.9412 | In-sample fit (reference only) |
| **Test Accuracy** | **0.8243** | Overall correct classification rate |
| Precision (class 1) | 0.8425 | Of predicted "Yes", 84.3% are correct |
| Recall / Sensitivity (class 1) | 0.8662 | Of actual "Yes", 86.6% are captured |
| F1-Score (class 1) | 0.8542 | Harmonic mean of precision and recall |
| ROC-AUC | 0.9141 | Discrimination ability across all thresholds |
| Specificity (class 0) | 0.7629 | Of actual "No", 76.3% are correctly identified |
| Balanced Accuracy | 0.8145 | Mean of sensitivity and specificity |
| Generalization Gap | 11.69 pp | Train − Test accuracy (overfitting indicator) |

### Per-Class Classification Report

```
              precision    recall  f1-score   support

      No (0)       0.80      0.76      0.78        97
     Yes (1)       0.84      0.87      0.85       142

    accuracy                           0.82       239
   macro avg       0.82      0.81      0.82       239
weighted avg       0.82      0.82      0.82       239
```

### Confusion Matrix

```
                 Predicted
              No (0)   Yes (1)
Actual  No      74       23      ← 23 False Positives (FP)
        Yes     19      123      ← 19 False Negatives (FN)
```

| Error Type | Count | Rate | Operational Meaning |
|------------|-------|------|---------------------|
| True Negative (TN) | 74 | — | Correctly identified churn risk |
| True Positive (TP) | 123 | — | Correctly identified repeat intent |
| False Positive (FP) | 23 | 9.6% | Dish flagged as acceptable but student would not return |
| False Negative (FN) | 19 | 7.9% | Churn risk missed — **highest operational cost** |

The model exhibits **higher recall on the positive class** (0.87 vs 0.76 specificity), meaning it is biased toward predicting repeat intent. For mess management, false negatives (missed dissatisfaction) are typically costlier than false positives — suggesting a lower classification threshold (e.g., `τ < 0.5`) could be explored to increase sensitivity.

### Feature Importance (Mean Decrease in Impurity)

| Rank | Feature | MDI Score | Cumulative % |
|------|---------|-----------|----------------|
| 1 | Satisfaction Rating (1-5) | 0.2130 | 21.3% |
| 2 | Taste Rating (1-5) | 0.2071 | 42.0% |
| 3 | Temperature Rating (1-5) | 0.1838 | 60.3% |
| 4 | Hygiene Rating (1-5) | 0.1541 | 75.7% |
| 5 | Polarity Score | 0.1158 | 87.3% |
| 6 | Quantity Rating (1-5) | 0.0967 | 97.0% |
| 7 | Main Meals of the Day_Dinner | 0.0151 | 98.5% |
| 8 | Main Meals of the Day_Lunch | 0.0144 | 100.0% |

The top three ordinal features (Satisfaction, Taste, Temperature) account for **60.3%** of total impurity reduction. Sentiment polarity contributes **11.6%**, validating the inclusion of NLP-derived features alongside structured ratings. Meal session indicators are near-zero importance, indicating repeat intent is primarily driven by food quality signals rather than time-of-day effects.

---

## Operational Impact — How This Project Drives Improvement

The model and its exported artifacts translate raw student feedback into **actionable operational intelligence** for mess administrators, kitchen staff, and institutional decision-makers.

### 1. Early Warning System for At-Risk Dishes

Each new feedback submission can be scored in real time via `predict_new_feedback()` or batch inference on `random_forest_model.pkl`. Dishes with `P(Yes) < 0.5` are automatically flagged for review.

**Example inference outputs (from notebook):**

| Scenario | Ratings Profile | Prediction | Confidence |
|----------|----------------|------------|------------|
| High quality | Taste=5, Sat=5, Polarity=+0.8 | **Yes** | 96.85% |
| Poor quality | Taste=2, Sat=2, Polarity=−0.6 | **No** | 91.89% |
| Borderline | Taste=3, Sat=3, Polarity=+0.1 | **Yes** | 91.70% |

This enables **same-day corrective action** (e.g., adjusting recipes, portion sizes, or serving temperature) rather than waiting for weekly manual report reviews.

### 2. Root-Cause Prioritization via Feature Attribution

Feature importance rankings provide a quantitative hierarchy for improvement investments:

| Priority | Dimension | MDI Weight | Recommended Action |
|----------|-----------|------------|-------------------|
| **P1** | Satisfaction | 21.3% | Holistic quality audits; end-to-end meal experience review |
| **P1** | Taste | 20.7% | Recipe standardization; chef training; spice/seasoning QC |
| **P2** | Temperature | 18.4% | Serving workflow optimization; heated tray deployment |
| **P2** | Hygiene | 15.4% | Kitchen sanitation protocols; utensil/serving area checks |
| **P3** | Sentiment (NLP) | 11.6% | Monitor free-text themes in negative-polarity reviews |
| **P4** | Quantity | 9.7% | Portion calibration (lower ROI vs. taste/temperature) |

### 3. Data-Driven KPI Dashboards (Tableau Integration)

Three CSV exports in `data/` are structured for direct Tableau ingestion:

| File | Dashboard Use Case |
|------|-------------------|
| `ml_results_for_tableau.csv` | Per-dish prediction accuracy, confidence distributions, error analysis |
| `feature_importance_tableau.csv` | Executive summary — which quality dimensions matter most |
| `metrics_tableau.csv` | Model health monitoring — accuracy, AUC, F1 over retraining cycles |

Stakeholders can filter by meal session, rating thresholds, or prediction confidence to identify **systemic vs. isolated** quality failures.

### 4. Quantified Business Outcomes

| Outcome | Mechanism | Expected Effect |
|---------|-----------|-----------------|
| Reduced food waste | Flag low-repeat dishes before next service cycle | Fewer repeat preparations of unpopular items |
| Improved student retention | Targeted fixes on top-3 importance features | Higher mess patronage / meal plan satisfaction |
| Faster feedback loop | Automated scoring replaces manual triage | Hours → seconds per review |
| Evidence-based budgeting | Feature importance guides capex (equipment, training) | ROI-aligned resource allocation |
| Complaint trend detection | Polarity score + prediction confidence tracking | Early detection of quality degradation patterns |

### 5. Continuous Improvement Loop

```
Collect Feedback → Score with ML Model → Flag Low P(Yes) →
Investigate Root Cause (via feature importances) → Implement Fix →
Re-collect Feedback → Measure Metric Delta → Retrain Model
```

The serialized `.pkl` artifact supports periodic retraining as new survey data accumulates, enabling the model to adapt to seasonal menu changes and shifting student preferences.

---

## Inference API

### In-Notebook Function

```python
def predict_new_feedback(taste, quantity, temperature, hygiene, satisfaction,
                         meal_type, polarity):
    """
    Parameters
    ----------
    taste, quantity, temperature, hygiene, satisfaction : int
        Ordinal ratings on [1, 5]
    meal_type : str
        One of {'Breakfast', 'Lunch', 'Dinner'}
    polarity : float
        Sentiment polarity score, typically ∈ [-1, 1]

    Returns
    -------
    result : str
        'Yes' or 'No'
    probability : ndarray
        [P(No), P(Yes)] from predict_proba()
    """
```

### Standalone Model Loading

```python
import pickle
import pandas as pd

# Deserialize trained estimator
with open('models/random_forest_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Construct feature vector (must match training column order)
input_data = pd.DataFrame({
    'Taste Rating (1-5)': [4],
    'Quantity Rating (1-5)': [4],
    'Temperature Rating (1-5)': [4],
    'Hygiene Rating (1-5)': [4],
    'Satisfaction Rating (1-5)': [4],
    'Polarity Score': [0.5],
    'Main Meals of the Day_Dinner': [0],
    'Main Meals of the Day_Lunch': [1],
})

y_pred = model.predict(input_data)          # class label
y_proba = model.predict_proba(input_data)   # [P(0), P(1)]
```

---

## Visualizations

All plots are rendered at 300 DPI via `matplotlib` + `seaborn` and saved to `visualizations/`:

| Artifact | Visualization Type | Technical Detail |
|----------|-------------------|------------------|
| `feature_importance.png` | Horizontal bar chart | MDI scores, `viridis` palette |
| `confusion_matrix.png` | Annotated heatmap | `sns.heatmap`, integer cell annotations |
| `roc_curve.png` | ROC curve | `sklearn.metrics.roc_curve`, AUC in legend |
| `actual_vs_predicted.png` | Contingency heatmap | `YlOrRd` colormap, count-based cells |
| `performance_metrics.png` | Grouped bar chart | Accuracy, Precision, Recall, F1, ROC-AUC |

---

## Environment & Reproducibility

### Runtime

| Component | Version |
|-----------|---------|
| Python | 3.10.7 |
| Virtual environment | `.venv/` (isolated, `include-system-site-packages = false`) |
| Random seed | `42` (split, model, bootstrap) |

### Dependencies

| Package | Version Constraint | Purpose |
|---------|-------------------|---------|
| `pandas` | ≥ 1.5 | DataFrame operations, I/O |
| `numpy` | ≥ 1.23 | Numerical arrays |
| `scikit-learn` | ≥ 1.2 | `RandomForestClassifier`, metrics, `train_test_split` |
| `matplotlib` | ≥ 3.6 | Static plot generation |
| `seaborn` | ≥ 0.12 | Statistical heatmaps and bar plots |
| `openpyxl` | ≥ 3.0 | Excel workbook parsing |
| `jupyter` | ≥ 1.0 | Notebook execution kernel |

### Setup & Execution

```bash
cd "d:\ds project"

# Activate environment (Windows)
.venv\Scripts\activate

# Fresh install (if needed)
pip install pandas numpy scikit-learn matplotlib seaborn openpyxl jupyter

# Launch pipeline
jupyter notebook ml_model.ipynb
```

Execute all cells sequentially. The notebook is idempotent — re-running overwrites artifacts in `models/`, `visualizations/`, and `data/`.

---

## Limitations & Future Work

| Limitation | Impact | Proposed Mitigation |
|------------|--------|---------------------|
| 18.6% target attrition | Reduced training set (1,192 vs 1,465) | Relabel `Maybe` → Yes/No via semi-supervised or human review |
| Train-test gap (11.7 pp) | Mild overfitting | `GridSearchCV` with `max_depth` / `min_samples_leaf` tuning; k-fold CV |
| No text tokenization | NLP signal limited to scalar polarity | TF-IDF or transformer embeddings on free-text fields |
| Dish-level granularity unused | Cannot recommend per-item fixes | Entity encoding on `Which food item are you reviewing?` |
| Single hold-out split | Metric variance unknown | Stratified k-fold cross-validation (k=5) |
| No probability calibration | Confidence scores may be miscalibrated | Platt scaling or isotonic regression on `predict_proba()` |
| Static model | Does not auto-update | Scheduled retraining pipeline (cron / Airflow) |

---

## Technical Summary

| Property | Value |
|----------|-------|
| Task type | Binary classification |
| Algorithm | Random Forest (bagged decision trees) |
| Features | 8 (6 ordinal + 1 continuous + 2 binary OHE) |
| Training samples | 953 |
| Test samples | 239 |
| Test accuracy | **82.43%** |
| ROC-AUC | **91.41%** |
| Top predictor | Satisfaction Rating (MDI = 0.213) |
| Deployment artifact | `models/random_forest_model.pkl` |
| BI integration | Tableau CSV exports in `data/` |

---

## License & Data Governance

This is an academic data science project for institutional mess quality analytics. The underlying survey data contains student feedback and must not be distributed without appropriate authorization. Model artifacts and aggregated metrics may be shared with mess administration stakeholders under institutional data policies.
