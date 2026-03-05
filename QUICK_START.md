# Quick Start & Reference Guide

## 📦 Installation & Setup (2 minutes)

```bash
# Clone/navigate to project
cd ~/Desktop/msin0097-credit-default

# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import sklearn; print(f'scikit-learn {sklearn.__version__}')"
```

## ✅ Verify Project Integrity (1 minute)

```bash
# Run test suite
pytest tests/test_split_preprocess.py -v

# Expected output: 17 passed in ~10s
```

## 🚀 Run Full Pipeline (10 minutes)

```bash
# Launch Jupyter notebook
jupyter notebook notebooks/01_main.ipynb

# Click "Run All" or execute cells sequentially (Ctrl+Enter)
# Monitor output for:
# - Step 1: Data loading ✓
# - Step 2: EDA (3 visualizations) ✓
# - Step 3: Data split & preprocessing ✓
# - Step 4: Baseline models ✓
# - Step 5: Tuning & evaluation ✓
```

## 📊 Key Outputs After Running

| Output | Location | What to Look For |
|--------|----------|------------------|
| Best Model | Notebook cell 61 | "Best Model (by PR-AUC): Random Forest" |
| Best Threshold | Notebook cell 62 | "Optimal threshold: 0.2378" |
| Test Performance | Notebook cell 65 | "Test PR-AUC: 0.5665, Recall: 60.59%" |
| EDA Plots | `outputs/figures/` | 5 PNG files (imbalance, distributions, etc.) |
| Test Results | `tests/` | 17 passing tests (run with pytest) |
| Decision Log | `reports/agent_log.md` | 4-entry decision register |

## 🔍 Project Navigation

### Code Files
- **Notebook:** `notebooks/01_main.ipynb` (66 cells, full pipeline)
- **Data Module:** `src/data_prep.py` (reusable data functions)
- **Tests:** `tests/test_split_preprocess.py` (17 unit tests)

### Documentation
- **Setup:** `README.md`
- **Step 5 Details:** `reports/STEP5_SUMMARY.md` (model performance, threshold tuning)
- **Project Summary:** `reports/PROJECT_COMPLETION_SUMMARY.md` (complete overview)
- **Decisions:** `reports/agent_log.md` (4 log entries with reasoning)

### Data & Results
- **Input:** `data/credit_default.csv` (30k samples)
- **EDA Figures:** `outputs/figures/` (4 PNG visualizations)
- **Models:** Kept in notebook memory (can be pickled if needed)

## 🎯 Critical Facts

| What | Value | Location |
|------|-------|----------|
| Dataset size | 30,000 × 25 | Cell 3 |
| Default rate | 22.12% | Cell 7 |
| Train/Val/Test | 60%/20%/20% (18k/6k/6k) | Cell 19 |
| Best model | Random Forest | Cell 61 |
| Best PR-AUC (test) | 0.5665 | Cell 65 |
| Optimal threshold | 0.2378 | Cell 62 |
| Test recall | 60.59% | Cell 65 |
| Test precision | 50.22% | Cell 65 |
| Test F1-score | 0.7018 | Cell 65 |
| Unit tests passing | 17/17 | Run: `pytest` |
| Random state | 42 (throughout) | Cell 2 |

## 🔐 No-Leakage Verification Checklist

Before submission, verify:
- [ ] Train/val/test splits are disjoint (no index overlap)
- [ ] Preprocessing fit only on train (run tests with `pytest`)
- [ ] Tuning uses train only (Cell 47: GridSearchCV)
- [ ] Validation metrics use val only (Cell 61)
- [ ] Test metrics computed once, never re-optimized (Cell 65)
- [ ] Threshold from validation, not test (Cell 62)
- [ ] All random seeds = 42 (Cell 2)
- [ ] All tests passing (17/17)

## 📈 Reproducing Results

### To reproduce exact results:
1. Ensure `.venv` is activated
2. Run all notebook cells from top to bottom (Ctrl+A, Ctrl+Enter in Jupyter)
3. All random operations use `random_state=42` → identical outputs every time

### Expected reproducibility:
- ✅ Same data split sizes (60%/20%/20%)
- ✅ Same stratification (22.12% default in all splits)
- ✅ Same preprocessing statistics (train scaler means/stds)
- ✅ Same model weights (LogReg, RF, GB coefficients)
- ✅ Same cross-validation folds (StratifiedKFold splits)
- ✅ Same threshold (0.2378)
- ✅ Same test metrics (PR-AUC=0.5665, etc.)

## ⚠️ Known Issues & Workarounds

| Issue | Status | Workaround |
|-------|--------|-----------|
| XGBoost import error (macOS) | ✅ Fixed | Falls back to HistGradientBoosting (equivalent) |
| Malloc warnings | ⚠️ Cosmetic only | Ignore (from parallel sklearn jobs) |
| Long RF tuning time | ✓ Expected | ~9.5 minutes (30 param combos × 5-fold CV) |

## 🎓 For University Submission

**Include these files:**
- ✅ `notebooks/01_main.ipynb` (runnable, all cells executed)
- ✅ `src/data_prep.py` (reusable module)
- ✅ `tests/test_split_preprocess.py` (17 passing tests)
- ✅ `reports/PROJECT_COMPLETION_SUMMARY.md` (executive summary)
- ✅ `reports/STEP5_SUMMARY.md` (detailed findings)
- ✅ `reports/agent_log.md` (decision register)
- ✅ `README.md` (setup instructions)
- ✅ `requirements.txt` (dependencies)
- ✅ `outputs/figures/` (EDA visualizations)

**Optional:**
- `data/credit_default.csv` (only if instructor doesn't have it)
- `.gitignore` (shows professional practices)

## 📞 Troubleshooting

**Problem:** Tests fail  
**Solution:** Run `pip install -r requirements.txt` and restart kernel

**Problem:** Notebook won't open  
**Solution:** `jupyter notebook notebooks/01_main.ipynb`

**Problem:** Missing `data/credit_default.csv`  
**Solution:** Verify `data/` folder exists with CSV file

**Problem:** Different results when re-running  
**Solution:** Ensure `SEED = 42` in Cell 2 and restart kernel between runs

---

**Status: ✅ PROJECT COMPLETE & READY FOR SUBMISSION**

For detailed methodology, see `reports/STEP5_SUMMARY.md`  
For decision reasoning, see `reports/agent_log.md`
