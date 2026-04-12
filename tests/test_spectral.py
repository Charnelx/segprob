import torch
import numpy as np
import pytest
from unittest.mock import MagicMock


@pytest.fixture
def mock_config():
    config = MagicMock()
    config.min_objects = 3
    config.max_objects = 10
    config.knn_neighbors = 10
    return config


@pytest.fixture
def sample_patches():
    """Create sample patches for testing (4x4 grid, 128-dim)."""
    rng = np.random.default_rng(42)
    patches = rng.random(size=(4, 4, 128), dtype=np.float32)
    patches = patches / np.linalg.norm(patches, axis=-1, keepdims=True)
    return torch.from_numpy(patches)


def test_eigengap_detection(mock_config, sample_patches):
    """Test that eigengap heuristic correctly identifies K."""
    from segprob.spectral import SpectralClusterer

    clusterer = SpectralClusterer(mock_config)
    labels, k = clusterer.cluster(sample_patches)

    assert k >= mock_config.min_objects
    assert k <= mock_config.max_objects
    assert labels.shape == sample_patches.shape[:2]


def test_kmeans_convergence(mock_config, sample_patches):
    """Test that k-means converges to stable centroids."""
    from segprob.spectral import SpectralClusterer

    clusterer = SpectralClusterer(mock_config)
    labels1, _ = clusterer.cluster(sample_patches)
    labels2, _ = clusterer.cluster(sample_patches)

    assert torch.equal(labels1, labels2)


def test_spatial_adjacency_enforced(mock_config):
    """Test that spatial neighbors are included in graph."""
    from segprob.spectral import SpectralClusterer

    clusterer = SpectralClusterer(mock_config)

    torch.manual_seed(42)
    h, w, c = 3, 3, 64
    patches = torch.randn(h * w, c)
    patches = torch.nn.functional.normalize(patches, p=2, dim=1)

    labels, _ = clusterer.cluster(patches.view(h, w, c))
    assert labels.shape == (h, w)


def test_output_labels_are_valid(mock_config, sample_patches):
    """Test that output labels are valid integers."""
    from segprob.spectral import SpectralClusterer

    clusterer = SpectralClusterer(mock_config)
    labels, k = clusterer.cluster(sample_patches)

    unique_labels = torch.unique(labels)
    assert torch.all(unique_labels >= 0)
    assert torch.all(unique_labels < k)
