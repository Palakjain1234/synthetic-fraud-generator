"""Tests for Engine A (Row Completion)."""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent / "src"))

from engine_a import GReaTRowCompletion, SimpleImputationCompletion


@pytest.fixture
def sample_data():
    """Create sample training data."""
    np.random.seed(42)
    return pd.DataFrame({
        'feature_a': np.random.randn(100),
        'feature_b': np.random.randint(0, 10, 100),
        'feature_c': np.random.choice(['cat', 'dog', 'bird'], 100)
    })


def test_simple_imputation_train(sample_data):
    """Test simple imputation training."""
    engine = SimpleImputationCompletion()
    engine.train(sample_data)
    
    assert len(engine.medians) > 0
    assert len(engine.modes) > 0
    assert 'feature_a' in engine.medians
    assert 'feature_c' in engine.modes


def test_simple_imputation_complete(sample_data):
    """Test simple imputation row completion."""
    engine = SimpleImputationCompletion()
    engine.train(sample_data)
    
    partial_row = {'feature_a': 1.5}
    completed = engine.complete_row(partial_row, num_samples=3)
    
    assert len(completed) == 3
    assert 'feature_a' in completed.columns
    assert 'feature_b' in completed.columns
    assert 'feature_c' in completed.columns
    assert all(completed['feature_a'] == 1.5)


def test_simple_imputation_save_load(sample_data, tmp_path):
    """Test simple imputation save and load."""
    engine = SimpleImputationCompletion()
    engine.train(sample_data)
    
    # Save
    engine.save(tmp_path)
    assert (tmp_path / "imputation_stats.pkl").exists()
    
    # Load
    engine2 = SimpleImputationCompletion()
    engine2.load(tmp_path)
    
    assert engine.medians == engine2.medians
    assert engine.modes == engine2.modes


@pytest.mark.skip(reason="Requires be_great installation and is slow")
def test_great_row_completion_train(sample_data):
    """Test GReaT row completion training."""
    engine = GReaTRowCompletion(
        llm_model="distilgpt2",
        epochs=1,
        batch_size=8
    )
    
    engine.train(sample_data)
    assert engine.model is not None
    assert engine.feature_names == list(sample_data.columns)


@pytest.mark.skip(reason="Requires be_great installation and is slow")
def test_great_row_completion_complete(sample_data):
    """Test GReaT row completion."""
    engine = GReaTRowCompletion(
        llm_model="distilgpt2",
        epochs=1,
        batch_size=8
    )
    engine.train(sample_data)
    
    partial_row = {'feature_a': 1.5}
    completed = engine.complete_row(partial_row, num_samples=2)
    
    assert len(completed) == 2
    assert set(completed.columns) == set(sample_data.columns)
