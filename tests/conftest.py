import pytest
import tempfile
import shutil
import pandas as pd
import numpy as np
from pathlib import Path


@pytest.fixture
def temp_dir():
    """Provide a temporary directory that gets cleaned up after the test."""
    temp_path = tempfile.mkdtemp()
    yield Path(temp_path)
    shutil.rmtree(temp_path)


@pytest.fixture
def sample_data():
    """Provide sample graph data for testing."""
    return pd.DataFrame({
        'u': [0, 1, 2, 0, 1],
        'i': [1, 2, 0, 2, 0], 
        'ts': [1, 2, 3, 4, 5],
        'label': [1, 0, 1, 0, 1],
        'idx': [0, 1, 2, 3, 4]
    })


@pytest.fixture
def sample_graph_edges():
    """Provide sample edge list for graph construction."""
    return np.array([
        [0, 1, 1.0],
        [1, 2, 2.0], 
        [2, 0, 3.0],
        [0, 2, 4.0],
        [1, 0, 5.0]
    ])


@pytest.fixture
def mock_model_config():
    """Provide mock configuration for model testing."""
    return {
        'n_degree': 10,
        'n_head': 2,
        'n_feat': 172,
        'n_layer': 1,
        'drop_out': 0.1,
        'memory_dim': 172,
        'time_dim': 172,
        'message_dim': 172,
        'memory_update_at_start': True,
        'use_memory': True,
        'use_source_embedding_in_message': False,
        'use_destination_embedding_in_message': False,
        'use_raw_message_and_aggregation': False,
        'aggregator': 'last',
        'memory_updater': 'gru',
        'message_function': 'identity',
        'mean_time_shift_src': 0,
        'std_time_shift_src': 1,
        'mean_time_shift_dst': 0,
        'std_time_shift_dst': 1
    }


@pytest.fixture
def sample_csv_file(temp_dir, sample_data):
    """Create a temporary CSV file with sample data."""
    csv_path = temp_dir / "sample_data.csv"
    sample_data.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture
def mock_device():
    """Provide mock device configuration."""
    return "cpu"


@pytest.fixture
def mock_args():
    """Provide mock command line arguments."""
    class MockArgs:
        def __init__(self):
            self.data = "example"
            self.n_degree = 10
            self.n_head = 2
            self.n_layer = 1
            self.n_epoch = 50
            self.bs = 200
            self.lr = 0.0001
            self.drop_out = 0.1
            self.memory_dim = 172
            self.time_dim = 172
            self.message_dim = 172
            self.gpu = 0
            self.node_dim = 100
            self.time_encoding = "cosine"
            self.aggregator = "last"
            self.memory_updater = "gru"
            self.message_function = "identity"
            self.memory_update_at_start = True
            self.use_memory = True
            self.prefix = ""
            self.uniform = False
    
    return MockArgs()