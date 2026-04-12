import numpy as np
import pytest
from unittest.mock import MagicMock


@pytest.fixture
def synthetic_image():
    """Generate a synthetic RGB image (56x56 divisible by 14)."""
    rng = np.random.default_rng(42)
    return rng.integers(0, 255, size=(56, 56, 3), dtype=np.uint8)


@pytest.fixture
def synthetic_patches():
    """Generate synthetic DINOv2 patch tokens (4x4 grid, 768-dim)."""
    rng = np.random.default_rng(42)
    patches = rng.random(size=(4, 4, 768), dtype=np.float32)
    patches = patches / np.linalg.norm(patches, axis=-1, keepdims=True)
    return patches


@pytest.fixture
def mock_dino_model(mocker):
    """Mock the DINOv2 model to avoid downloading 300MB+ weights."""
    mock_model = MagicMock()
    mock_features = MagicMock()
    mock_features.__getitem__ = lambda self, _: MagicMock(
        reshape=lambda h, w, c: np.random.rand(h, w, c).astype(np.float32)
    )
    mock_model.forward_features.return_value = {"x_norm_patchtokens": MagicMock()}
    mocker.patch("segprob.dino.torch.hub.load", return_value=mock_model)
    return mock_model


@pytest.fixture
def mock_config():
    """Create a mock config for testing."""
    config = MagicMock()
    config.device = "cpu"
    config.use_dino = True
    config.dino_model = "dinov2_vitb14_reg"
    config.min_objects = 3
    config.max_objects = 15
    config.absorb_isolated_islands = True
    config.min_island_ratio = 0.005
    return config
