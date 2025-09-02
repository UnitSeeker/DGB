"""Validation tests to ensure testing infrastructure works correctly."""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path


def test_pytest_works():
    """Basic test to validate pytest is working."""
    assert True


def test_sample_data_fixture(sample_data):
    """Test that sample_data fixture provides valid data."""
    assert isinstance(sample_data, pd.DataFrame)
    assert len(sample_data) == 5
    assert 'u' in sample_data.columns
    assert 'i' in sample_data.columns
    assert 'ts' in sample_data.columns


def test_temp_dir_fixture(temp_dir):
    """Test that temp_dir fixture provides a valid temporary directory."""
    assert isinstance(temp_dir, Path)
    assert temp_dir.exists()
    assert temp_dir.is_dir()


def test_sample_graph_edges_fixture(sample_graph_edges):
    """Test that sample_graph_edges fixture provides valid edge data."""
    assert isinstance(sample_graph_edges, np.ndarray)
    assert sample_graph_edges.shape == (5, 3)


def test_mock_config_fixture(mock_model_config):
    """Test that mock_model_config provides valid configuration."""
    assert isinstance(mock_model_config, dict)
    assert 'n_degree' in mock_model_config
    assert 'n_head' in mock_model_config
    assert mock_model_config['n_degree'] == 10


def test_csv_file_fixture(sample_csv_file):
    """Test that sample_csv_file fixture creates a valid CSV file."""
    assert sample_csv_file.exists()
    assert sample_csv_file.suffix == '.csv'
    
    # Read the CSV and verify content
    df = pd.read_csv(sample_csv_file)
    assert len(df) == 5
    assert 'u' in df.columns


@pytest.mark.unit
def test_unit_marker():
    """Test that unit marker works."""
    assert True


@pytest.mark.integration  
def test_integration_marker():
    """Test that integration marker works."""
    assert True


@pytest.mark.slow
def test_slow_marker():
    """Test that slow marker works."""
    assert True


def test_mock_functionality(mocker):
    """Test that pytest-mock is working."""
    mock_function = mocker.Mock(return_value=42)
    result = mock_function()
    assert result == 42
    mock_function.assert_called_once()