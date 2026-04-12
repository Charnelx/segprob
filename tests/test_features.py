import torch
import pytest
from unittest.mock import MagicMock, patch


@pytest.fixture
def mock_config():
    config = MagicMock()
    config.device = "cpu"
    config.use_dino = True
    config.dino_model = "dinov2_vitb14_reg"
    return config


def test_extract_returns_tensor(mock_config, synthetic_image):
    """Test that extract returns a torch tensor."""
    with patch("segprob.dino.torch.hub.load") as mock_load:
        mock_model = MagicMock()
        mock_features = MagicMock()
        grid_h, grid_w = 4, 4
        mock_features.__getitem__ = lambda self, _: torch.randn(1, grid_h * grid_w, 768)
        mock_model.forward_features.return_value = {"x_norm_patchtokens": mock_features}
        mock_load.return_value = mock_model

        from segprob.features import FeatureExtractor

        extractor = FeatureExtractor(mock_config)
        patches = extractor.extract(synthetic_image)

        assert isinstance(patches, torch.Tensor)


def test_extract_output_shape(mock_config, synthetic_image):
    """Test that extract returns correct shape (H_p, W_p, C)."""
    with patch("segprob.dino.torch.hub.load") as mock_load:
        mock_model = MagicMock()
        mock_features = MagicMock()
        grid_h, grid_w = 4, 4
        mock_tokens = torch.randn(1, grid_h * grid_w, 768)
        mock_features.__getitem__ = lambda self, _: mock_tokens
        mock_model.forward_features.return_value = {"x_norm_patchtokens": mock_features}
        mock_load.return_value = mock_model

        from segprob.features import FeatureExtractor

        extractor = FeatureExtractor(mock_config)
        patches = extractor.extract(synthetic_image)

        assert patches.shape[0] == grid_h
        assert patches.shape[1] == grid_w
        assert patches.shape[2] == 768


def test_extract_l2_normalized(mock_config, synthetic_image):
    """Test that output is L2 normalized on last dimension."""
    with patch("segprob.dino.torch.hub.load") as mock_load:
        mock_model = MagicMock()
        mock_features = MagicMock()
        mock_tokens = torch.randn(1, 16, 768)
        mock_features.__getitem__ = lambda self, _: mock_tokens
        mock_model.forward_features.return_value = {"x_norm_patchtokens": mock_features}
        mock_load.return_value = mock_model

        from segprob.features import FeatureExtractor

        extractor = FeatureExtractor(mock_config)
        patches = extractor.extract(synthetic_image)

        norms = torch.norm(patches, p=2, dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_extract_on_cpu_device(mock_config, synthetic_image):
    """Test that output tensor is on configured device."""
    with patch("segprob.dino.torch.hub.load") as mock_load:
        mock_model = MagicMock()
        mock_features = MagicMock()
        mock_tokens = torch.randn(1, 16, 768)
        mock_features.__getitem__ = lambda self, _: mock_tokens
        mock_model.forward_features.return_value = {"x_norm_patchtokens": mock_features}
        mock_load.return_value = mock_model

        from segprob.features import FeatureExtractor

        extractor = FeatureExtractor(mock_config)
        patches = extractor.extract(synthetic_image)

        assert patches.device.type == "cpu"
