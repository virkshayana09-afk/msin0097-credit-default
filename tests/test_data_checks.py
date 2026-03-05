"""Simple data checks for coursework reproducibility.

- Loads `data/credit_default.csv` (expected in repo)
- Prints shape
- Reports missing values
- Detects candidate target columns (e.g., 'default')

Run with: `pytest -q tests/test_data_checks.py -q` or simply `pytest`.
"""

import os
import pandas as pd


def test_load_and_inspect():
    root = os.path.dirname(os.path.dirname(__file__))
    csv_path = os.path.join(root, "data", "credit_default.csv")
    assert os.path.exists(csv_path), f"Data file not found: {csv_path}"

    df = pd.read_csv(csv_path)

    # Print basic info for quick visibility when running tests
    print("Data shape:", df.shape)

    # Missing values check (report only)
    total_missing = int(df.isnull().sum().sum())
    print("Total missing values:", total_missing)

    # Candidate target detection: look for column names containing 'default' (case-insensitive)
    candidate_targets = [c for c in df.columns if "default" in c.lower()]
    print("Candidate target columns:", candidate_targets)

    # Basic assertions to ensure the dataset loaded and candidate targets were found
    assert df.shape[0] > 0, "Dataset appears empty"
    assert len(candidate_targets) > 0, (
        "No candidate target columns found. Expected a column name containing 'default'"
    )
