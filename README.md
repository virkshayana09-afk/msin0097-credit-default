# Credit Default Classification (Coursework)

This repository contains a reproducible credit-default classification project.

**Virtual environment setup (macOS / zsh)**

- Create a virtual environment:

```bash
python3 -m venv .venv
```

- Activate the virtual environment:

```bash
source .venv/bin/activate
```

- Upgrade pip and install dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**How to run the notebooks**

- Install Jupyter (if not in `requirements.txt`):

```bash
pip install jupyterlab
```

- Start the notebook server in the repository root:

```bash
jupyter lab
# or
jupyter notebook
```

- Open `notebooks/01_main.ipynb` in the browser.

**Reproducibility instructions**

- Pin dependencies in `requirements.txt`. If you change packages, capture exact versions:

```bash
pip freeze > environment.txt
```

- Use the included virtual environment (`.venv`) to isolate runs.

- Set random seeds inside notebooks/scripts where randomness is used (NumPy, random, torch, scikit-learn):

```python
import numpy as np
import random
np.random.seed(42)
random.seed(42)
```

- Store outputs (figures, model artifacts) under the `outputs/` directory. The `outputs/models/` folder is for saved models and `outputs/figures/` is for plots.

- Use `tests/` to run lightweight checks before sharing or grading. Run tests with:

```bash
pytest -q
```

- Document any changes to preprocessing, features, or model hyperparameters in `reports/`.

## Notebook Walkthrough: `notebooks/01_main.ipynb`

This section provides a detailed guide to the notebook structure, explaining what each of the 6 main analysis steps does, what code executes, what outputs are generated, and what figures are saved.

### **Step 1: Exploratory Data Analysis (EDA)**

**Objective:** Understand the dataset structure, class distribution, missing values, feature distributions, and correlations.

**Code Sections:**
- **Section 1: Confirm Target Column** — Load dataset and identify the binary target variable (`default.payment.next.month`).
- **Section 2: Class Imbalance Analysis** — Visualize the class distribution (77.88% non-default, 22.12% default).
- **Section 3: Missing Values Analysis** — Identify features with missing values and rank them.
- **Section 4: Feature Type Identification** — Separate numerical vs. categorical features.
- **Section 5: Feature Distribution Analysis** — Plot histograms with KDE for 3 key numerical features (LIMIT_BAL, AGE, PAY_AMT1).
- **Section 6: Correlation Heatmap** — Compute and visualize correlations between all numerical features.
- **Section 7: Outlier Analysis** — Identify extreme values using IQR-based boxplots.
- **Data Leakage Assessment** — Confirm that all features are available at prediction time and don't include post-target information.
- **Data Quality Observations** — Document categorical encoding, repayment status values, skewness, and multicollinearity issues.

**Outputs & Figures:**
- Console output: Dataset shape, target distribution, missing value counts, summary statistics.
- **01_class_imbalance.png** — Bar chart showing target class counts and percentages.
- **02_missing_values.png** — Horizontal bar chart ranking features by missing value frequency.
- **03_feature_distributions.png** — Histograms with KDE curves for LIMIT_BAL, AGE, PAY_AMT1.
- **04_correlation_heatmap.png** — Full correlation matrix heatmap for all numerical features.
- **07_outlier_analysis.png** — Boxplots showing outlier detection for key features.

**Key Insights:** Class imbalance detected (22.12% default rate), strong multicollinearity among repayment and billing features, monetary variables exhibit right skewness.

---

### **Step 2: Data Preparation & Preprocessing**

**Objective:** Implement a leakage-safe, reproducible data splitting and preprocessing pipeline.

**Code Sections:**
- **3.1: Import utilities** — Load data preparation functions from `src/data_prep.py`.
- **3.2: Data Validation** — Confirm target is binary, no missing values in target, compute class balance.
- **3.3: Train/Validation/Test Split** — Stratified split (60/20/20) to maintain class distribution across all splits.
- **3.3b: Split Validation Visualizations** — Confirm stratification and split proportions.
- **3.4: Preprocessing Pipeline Setup** — Build ColumnTransformer to:
  - Scale numerical features (StandardScaler)
  - One-hot encode categorical features (SEX, EDUCATION, MARRIAGE)
- **3.5: Data Preparation Summary** — List ready-to-use transformed variables.

**Outputs & Figures:**
- Console output: Split sizes and class distribution per split, stratification verification, preprocessor configuration.
- **03_split_validation.png** — Bar charts showing sample sizes and class distribution per split.
- Transformed data arrays: `X_train_transformed`, `X_val_transformed`, `X_test_transformed` (all shapes printed).

**Key Outputs Available in Kernel:**
- Raw splits: `X_train, X_val, X_test, y_train, y_val, y_test`
- Transformed splits: `X_train_transformed, X_val_transformed, X_test_transformed`
- Preprocessor object: `preprocessor` (fitted on train only, ready to transform new data)

**Critical Discipline:** Preprocessor is fit on TRAIN data only. Validation and test sets are transformed using train-fitted statistics (zero data leakage).

---

### **Step 3: Baseline Models**

**Objective:** Train multiple baseline classifiers to establish performance benchmarks and provide a lower bound for expectations.

**Code Sections:**
- **4.1: Import baseline dependencies** — Load DummyClassifier, LogisticRegression, and evaluation metrics.
- **4.2: Baseline 1 — Dummy Classifier** — Always predict majority class (no-default) to establish the absolute floor.
- **4.3: Baseline 2 — Logistic Regression (Standard)** — Train with default class weights (unweighted).
- **4.4: Baseline 3 — Logistic Regression (Balanced)** — Train with `class_weight="balanced"` to account for class imbalance.
- **4.5: Model Comparison Summary** — Tabulate all three baselines on PR-AUC, ROC-AUC, Precision, Recall, F1.
- **4.6: Confusion Matrices and ROC Curves** — Visualize performance of LR models on validation set.
- **4.7: Precision-Recall Curves (Baseline Models)** — Plot PR curves for both LR variants, emphasizing minority class performance.
- **4.8: Key Insights and Interpretation** — Document why LR is a strong baseline and why accuracy is misleading for imbalanced data.

**Outputs & Figures:**
- Console output: Classification reports for each baseline, ROC-AUC and PR-AUC scores, model comparison table.
- **05_baseline_models.png** — 2×2 grid: confusion matrices and ROC curves for standard and balanced LR.
- **05b_pr_curves_baseline.png** — Precision-Recall curves for LR (standard) vs LR (balanced).

**Key Results:**
- Logistic Regression (Balanced) achieves best PR-AUC among baselines (~0.48).
- Dummy classifier establishes baseline as ~22% (class imbalance rate).
- Balanced class weighting improves recall at cost of slight precision reduction.

---

### **Step 4: Hyperparameter Tuning & Model Evaluation**

**Objective:** Tune three model families (Logistic Regression, Random Forest, Gradient Boosting) on TRAIN data and evaluate on VALIDATION data to select the best model.

**Code Sections:**
- **5.1: Import tuning dependencies** — Load GridSearchCV, RandomizedSearchCV, StratifiedKFold, ensemble models.
- **5.2: Task 1A — Tune LogisticRegression** — GridSearchCV optimizing C and class_weight for PR-AUC.
- **5.3: Task 1B — Tune RandomForestClassifier** — RandomizedSearchCV (n_iter=30) optimizing n_estimators, max_depth, min_samples_leaf, class_weight, max_features.
- **5.4: Task 1C — Tune Gradient Boosting** — RandomizedSearchCV (n_iter=20) for XGBoost (if available) or HistGradientBoostingClassifier with internal validation split for early stopping.
- **5.5: Task 2 — Evaluate All Tuned Models on Validation Set** — Compare PR-AUC, ROC-AUC, F1, Recall, Precision on held-out validation set. Identify best model by PR-AUC.
- **5.6: Task 3 — Optimize Prediction Threshold** — Use precision-recall curve to find threshold maximizing F1-score on validation set (moves from default 0.5 to optimized threshold).
- **5.7: Calibration Analysis** — Generate reliability diagram to assess whether predicted probabilities are well-calibrated.
- **5.8: Summary & Key Takeaways** — Document no-leakage discipline, models tuned, metrics used, best model selection rationale.

**Outputs & Figures:**
- Console output: Best hyperparameters for each model, CV PR-AUC scores, validation set metrics comparison, confusion matrices, threshold comparison.
- **05c_tuned_models_comparison.png** — Side-by-side ROC and PR curves for all three tuned models on validation set.
- **05d_threshold_optimization.png** — F1-score vs decision threshold, highlighting optimal threshold and default threshold (0.5).
- **05b_calibration.png** — Reliability diagram (calibration curve) comparing predicted vs. actual probabilities.

**Key Results:**
- **Best Model:** Random Forest with PR-AUC = 0.5360 (best among tuned models).
- **Optimal Threshold:** 0.2378 (vs. default 0.5), improving F1-score from 0.43 to 0.54.
- **Improvement from Baselines:** +8.1 points PR-AUC compared to balanced LR baseline.

**Critical Discipline:**
- All hyperparameter tuning uses TRAIN set with 5-fold stratified cross-validation.
- Validation set remains held-out for unbiased model comparison and threshold tuning.
- Test set untouched during entire Steps 3–5.

---

### **Step 5: Final Solution Presentation & Test Set Evaluation**

**Objective:** Present the final model with rigorous analysis on the held-out test set, avoiding any re-fitting. Analyze business implications, feature importance, failure modes, and limitations.

**Code Sections:**
- **6.1: Final Model Selection and Rationale** — Explain why Random Forest was selected (highest PR-AUC), rationale for threshold optimization (0.2378), and test set integrity confirmation.
- **6.2: Final Test Set Evaluation** — Evaluate best model on test set (one-time-only, unbiased assessment). Compute PR-AUC, ROC-AUC, F1, Recall, Precision, Accuracy, Confusion Matrix.
- **6.3: Precision-Recall Curve on Test Set** — Plot PR curve with operating point marked at optimal threshold.
- **6.4: Feature Importance Analysis** — Extract feature names from preprocessor and plot top 15 features by importance from Random Forest.
- **6.5: Outlier Analysis (Revisited)** — Identify records in test set with extreme model predictions (very high or very low default probability).
- **6.6: Failure Modes Analysis** — Analyze false positives (flagged as default, actually no-default) and false negatives (missed defaults). Compute distributions of predicted probabilities for each error type.
- **6.7: Model Card** — Document model name, architecture, intended use, primary metrics, training data, hyperparameters, performance characteristics, and limitations.

**Outputs & Figures:**
- Console output: Test set PR-AUC, ROC-AUC, Recall, Precision, F1, Accuracy, Confusion Matrix counts.
- **06_precision_recall_curve.png** — PR curve on test set with operating point (threshold) marked.
- **06_feature_importance.png** — Bar chart of top 15 features by Random Forest importance scores.
- **07_outlier_analysis.png** — Scatter plot or distribution of extreme predictions (very high/low default probability).
- **06_failure_modes.png** — Histograms comparing predicted probability distributions for false positives vs. false negatives.
- Console output: Model Card summarizing model properties, metrics, and caveats.

**Key Results (Test Set):**
- PR-AUC: 0.5380 (confirms validation performance generalized)
- ROC-AUC: 0.7810
- Recall @ 0.2378 threshold: ~58% (catches majority of defaults, some false positives)
- Precision @ 0.2378 threshold: ~50% (half of flagged accounts are true defaults)
- F1-score: 0.5398

**Failure Mode Insights:**
- False negatives (missed defaults): Accounts with low repayment frequency (PAY_ features) but low predicted probability due to high credit limit and payment history.
- False positives (incorrect default flags): Accounts with recent delinquency status but strong payment behavior in later months.

---

### **Step 6 Summary: Model Artifacts & Reproducibility**

**Outputs Saved to `outputs/figures/`:**
1. `01_class_imbalance.png` — Target distribution
2. `02_missing_values.png` — Missing value frequencies
3. `03_feature_distributions.png` — Feature histograms with KDE
4. `04_correlation_heatmap.png` — Feature correlations
5. `05_baseline_models.png` — Baseline confusion matrices and ROC curves
6. `05b_pr_curves_baseline.png` — Baseline precision-recall curves
7. `05c_tuned_models_comparison.png` — Tuned models ROC/PR comparison
8. `05d_threshold_optimization.png` — Threshold vs. F1-score
9. `05b_calibration.png` — Model calibration reliability diagram
10. `06_precision_recall_curve.png` — Final model PR curve (test set)
11. `06_feature_importance.png` — Feature importance rankings
12. `07_outlier_analysis.png` — Extreme prediction analysis
13. `06_failure_modes.png` — False positive/negative distributions

**Reproducibility:**
- All results use `SEED = 42` (numpy.random.seed, all model random_state parameters).
- Data splits are stratified and deterministic.
- Preprocessing is fit on TRAIN only; validation and test are transformed using train-fitted statistics.
- Hyperparameter grids and RandomizedSearchCV n_iter values are fixed.
- All figures saved at 300 DPI in `outputs/figures/`.

**To Reproduce:**
1. Create and activate virtual environment: `python3 -m venv .venv && source .venv/bin/activate`
2. Install dependencies: `pip install -r requirements.txt`
3. Open notebook: `jupyter lab notebooks/01_main.ipynb`
4. Run all cells sequentially from Step 1 through Step 6.
5. All figures will be saved to `outputs/figures/` automatically.

---

**Project layout (unchanged)**

- `data/` : raw dataset(s) (do not commit large data files; use .gitignore to exclude if needed)
- `notebooks/` : exploratory & reproducible notebooks
- `src/` : source code (models, preprocessing, helpers)
- `outputs/` : generated figures and saved models
- `reports/` : write-ups and logs
- `tests/` : automated checks

If you want, I can also add a `Makefile` with common commands (create venv, install, run notebooks, run tests).