import numpy as np
import torch
import pytest
from unittest.mock import MagicMock, patch


@pytest.fixture
def mock_config():
    config = MagicMock()
    config.device = "cpu"
    config.use_dino = True
    config.dino_model = "dinov2_vitb14_reg"
    config.min_objects = 3
    config.max_objects = 10
    config.absorb_isolated_islands = True
    config.min_island_ratio = 0.005
    return config


@pytest.fixture
def synthetic_image():
    """Create a synthetic image divisible by 14."""
    rng = np.random.default_rng(42)
    return rng.integers(0, 255, size=(56, 56, 3), dtype=np.uint8)


def test_segmenter_initialization(mock_config):
    """Test that segmenter initializes correctly."""
    with patch("segprob.dino.torch.hub.load"):
        from segprob.segmenter import ProbabilisticSegmenter

        segmenter = ProbabilisticSegmenter(mock_config)
        assert segmenter.config == mock_config
        assert segmenter.extractor is not None
        assert segmenter.clusterer is not None


def test_segment_returns_label_map_and_metrics(mock_config, synthetic_image):
    """Test that segment returns a label map and metrics."""
    mock_patches = torch.randn(4, 4, 768)

    with patch("segprob.features.FeatureExtractor.extract", return_value=mock_patches):
        with patch("segprob.spectral.SpectralClusterer.cluster") as mock_cluster:
            mock_cluster.return_value = (torch.randint(0, 3, (4, 4)), 3)

            from segprob.segmenter import ProbabilisticSegmenter

            segmenter = ProbabilisticSegmenter(mock_config)
            label_map, metrics = segmenter.segment(synthetic_image)

            assert isinstance(label_map, np.ndarray)
            assert isinstance(metrics, list)


def test_segment_label_map_shape(mock_config, synthetic_image):
    """Test that label map matches image shape."""
    mock_patches = torch.randn(4, 4, 768)

    with patch("segprob.features.FeatureExtractor.extract", return_value=mock_patches):
        with patch("segprob.spectral.SpectralClusterer.cluster") as mock_cluster:
            mock_cluster.return_value = (torch.randint(0, 3, (4, 4)), 3)

            from segprob.segmenter import ProbabilisticSegmenter

            segmenter = ProbabilisticSegmenter(mock_config)
            label_map, _ = segmenter.segment(synthetic_image)

            assert label_map.shape == (56, 56)


def test_segment_metrics_has_required_fields(mock_config, synthetic_image):
    """Test that metrics contain required fields."""
    mock_patches = torch.randn(4, 4, 768)

    with patch("segprob.dino.torch.hub.load"):
        with patch(
            "segprob.features.FeatureExtractor.extract", return_value=mock_patches
        ):
            with patch("segprob.spectral.SpectralClusterer.cluster") as mock_cluster:
                mock_cluster.return_value = (torch.randint(0, 3, (4, 4)), 3)

                from segprob.segmenter import ProbabilisticSegmenter

                segmenter = ProbabilisticSegmenter(mock_config)
                _, metrics = segmenter.segment(synthetic_image)

                if metrics:
                    required_keys = {"label", "x", "y", "max_sim", "best_n"}
                    assert all(required_keys.issubset(m.keys()) for m in metrics)


def test_absorb_isolated_segments_does_not_crash(mock_config):
    """Test that island absorption handles edge cases."""
    from segprob.segmenter import ProbabilisticSegmenter

    segmenter = ProbabilisticSegmenter(mock_config)

    label_map = np.zeros((56, 56), dtype=np.int32)
    label_map[0, 0] = 1

    result = segmenter._absorb_isolated_segments(label_map)
    assert result.shape == label_map.shape
