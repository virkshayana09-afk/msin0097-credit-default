"""Tests for data preparation and preprocessing pipeline.

Tests validate:
- Binary target constraint
- No data leakage (no index overlap)
- Split sizes match specification
- Preprocessor preserves row counts
"""

import os
import pandas as pd
import numpy as np
import pytest
from pathlib import Path

# Import data_prep functions
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
from data_prep import load_data, split_data, build_preprocessor


@pytest.fixture
def data():
    """Load the credit default dataset."""
    project_root = Path(__file__).parent.parent
    data_path = project_root / 'data' / 'credit_default.csv'
    return load_data(data_path)


class TestLoadData:
    """Tests for data loading."""
    
    def test_load_data_returns_dataframe(self, data):
        """Verify data is loaded as DataFrame."""
        assert isinstance(data, pd.DataFrame)
    
    def test_load_data_has_rows(self, data):
        """Verify dataset is not empty."""
        assert len(data) > 0
    
    def test_load_data_has_target(self, data):
        """Verify target column exists."""
        assert 'default.payment.next.month' in data.columns


class TestTargetValidation:
    """Tests for target column validation."""
    
    def test_target_exists(self, data):
        """Target column must exist."""
        target = 'default.payment.next.month'
        assert target in data.columns, f"Target '{target}' not found"
    
    def test_target_is_binary(self, data):
        """Target must be binary (2 unique values: 0, 1)."""
        target = 'default.payment.next.month'
        unique_vals = sorted(data[target].unique())
        assert unique_vals == [0, 1], f"Target not binary. Unique values: {unique_vals}"
    
    def test_no_missing_target(self, data):
        """Target must have no missing values."""
        target = 'default.payment.next.month'
        missing_count = data[target].isna().sum()
        assert missing_count == 0, f"Target has {missing_count} missing values"


class TestSplitData:
    """Tests for train/validation/test splitting."""
    
    def test_split_returns_dict(self, data):
        """split_data should return a dictionary."""
        result = split_data(data, 'default.payment.next.month')
        assert isinstance(result, dict)
    
    def test_split_has_required_keys(self, data):
        """Result must have train/val/test splits."""
        result = split_data(data, 'default.payment.next.month')
        required_keys = ['X_train', 'X_val', 'X_test', 'y_train', 'y_val', 'y_test', 'indices']
        for key in required_keys:
            assert key in result, f"Missing key: {key}"
    
    def test_split_sizes_60_20_20(self, data):
        """Splits should be approximately 60/20/20."""
        result = split_data(data, 'default.payment.next.month', test_size=0.2, val_size=0.2)
        n_total = len(data)
        n_train = len(result['X_train'])
        n_val = len(result['X_val'])
        n_test = len(result['X_test'])
        
        # Allow 1% tolerance
        tol = 0.01
        assert abs(n_train / n_total - 0.6) < tol, f"Train ratio {n_train/n_total:.3f} not ~0.6"
        assert abs(n_val / n_total - 0.2) < tol, f"Val ratio {n_val/n_total:.3f} not ~0.2"
        assert abs(n_test / n_total - 0.2) < tol, f"Test ratio {n_test/n_total:.3f} not ~0.2"
    
    def test_no_overlap_between_splits(self, data):
        """Train, validation, and test sets must have no index overlap."""
        result = split_data(data, 'default.payment.next.month')
        
        indices = result['indices']
        train_idx = set(indices['train_idx'])
        val_idx = set(indices['val_idx'])
        test_idx = set(indices['test_idx'])
        
        # Check pairwise intersections
        assert len(train_idx & val_idx) == 0, "Overlap between train and validation"
        assert len(train_idx & test_idx) == 0, "Overlap between train and test"
        assert len(val_idx & test_idx) == 0, "Overlap between validation and test"
    
    def test_split_covers_all_data(self, data):
        """All indices must be present in exactly one split."""
        result = split_data(data, 'default.payment.next.month')
        
        indices = result['indices']
        train_idx = set(indices['train_idx'])
        val_idx = set(indices['val_idx'])
        test_idx = set(indices['test_idx'])
        
        all_original = set(data.index)
        all_split = train_idx | val_idx | test_idx
        
        assert all_original == all_split, "Not all data included in splits or extra indices added"
    
    def test_stratification_maintains_class_distribution(self, data):
        """Target distribution should be similar in all splits."""
        result = split_data(data, 'default.payment.next.month')
        target = 'default.payment.next.month'
        
        # Compute proportions
        prop_train = result['y_train'].mean()
        prop_val = result['y_val'].mean()
        prop_test = result['y_test'].mean()
        prop_all = data[target].mean()
        
        # Allow 2% tolerance
        tol = 0.02
        assert abs(prop_train - prop_all) < tol, f"Train class distribution off by {abs(prop_train - prop_all):.3f}"
        assert abs(prop_val - prop_all) < tol, f"Val class distribution off by {abs(prop_val - prop_all):.3f}"
        assert abs(prop_test - prop_all) < tol, f"Test class distribution off by {abs(prop_test - prop_all):.3f}"


class TestPreprocessor:
    """Tests for preprocessing pipeline."""
    
    def test_build_preprocessor_returns_columntransformer(self, data):
        """build_preprocessor should return a ColumnTransformer."""
        from sklearn.compose import ColumnTransformer
        result = split_data(data, 'default.payment.next.month')
        X_train = result['X_train']
        
        preprocessor = build_preprocessor(X_train, categorical_features=['SEX', 'EDUCATION', 'MARRIAGE'])
        assert isinstance(preprocessor, ColumnTransformer)
    
    def test_preprocessor_fit_on_train(self, data):
        """Preprocessor must be fit on training data only."""
        result = split_data(data, 'default.payment.next.month')
        X_train = result['X_train']
        
        preprocessor = build_preprocessor(X_train, categorical_features=['SEX', 'EDUCATION', 'MARRIAGE'])
        # fit should work without error
        preprocessor.fit(X_train)
    
    def test_preprocessor_transform_preserves_rows(self, data):
        """Transform should not change number of rows."""
        result = split_data(data, 'default.payment.next.month')
        X_train = result['X_train']
        X_val = result['X_val']
        
        preprocessor = build_preprocessor(X_train, categorical_features=['SEX', 'EDUCATION', 'MARRIAGE'])
        preprocessor.fit(X_train)
        
        X_train_transformed = preprocessor.transform(X_train)
        X_val_transformed = preprocessor.transform(X_val)
        
        assert X_train_transformed.shape[0] == X_train.shape[0], "Train row count changed"
        assert X_val_transformed.shape[0] == X_val.shape[0], "Val row count changed"
    
    def test_preprocessor_no_leakage_transform_val_test(self, data):
        """Preprocessor fit on train should transform val/test without refitting."""
        result = split_data(data, 'default.payment.next.month')
        X_train = result['X_train']
        X_val = result['X_val']
        X_test = result['X_test']
        
        preprocessor = build_preprocessor(X_train, categorical_features=['SEX', 'EDUCATION', 'MARRIAGE'])
        preprocessor.fit(X_train)
        
        # Transform should work without error
        X_train_t = preprocessor.transform(X_train)
        X_val_t = preprocessor.transform(X_val)
        X_test_t = preprocessor.transform(X_test)
        
        assert X_train_t.shape[0] == len(X_train)
        assert X_val_t.shape[0] == len(X_val)
        assert X_test_t.shape[0] == len(X_test)
    
    def test_preprocessor_fit_does_not_accept_unfitted(self, data):
        """Calling transform before fit should raise error."""
        result = split_data(data, 'default.payment.next.month')
        X_train = result['X_train']
        X_val = result['X_val']
        
        preprocessor = build_preprocessor(X_train, categorical_features=['SEX', 'EDUCATION', 'MARRIAGE'])
        # Don't fit yet
        
        # Transform should fail
        with pytest.raises(Exception):  # NotFittedError
            preprocessor.transform(X_val)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
