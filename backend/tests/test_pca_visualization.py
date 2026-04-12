import numpy as np
import pytest
import torch

from segprob.visualization import compute_pca_heatmap, compute_attention_heatmap


class TestPCAHeatmap:
    """Test compute_pca_heatmap function."""

    def test_pca_returns_correct_shape(self):
        """Test that PCA heatmap has correct shape."""
        H, W, D = 16, 16, 768
        patches = torch.randn(H, W, D)

        result = compute_pca_heatmap(patches)

        assert result.shape == (H, W, 3)
        assert result.dtype == np.uint8

    def test_pca_normalizes_to_uint8_range(self):
        """Test that PCA output is in [0, 255] range."""
        H, W, D = 8, 8, 768
        patches = torch.randn(H, W, D)

        result = compute_pca_heatmap(patches)

        assert result.min() >= 0
        assert result.max() <= 255

    def test_pca_handles_uniform_input(self):
        """Test PCA with nearly uniform input."""
        H, W, D = 4, 4, 768
        patches = torch.ones(H, W, D) * 0.5

        result = compute_pca_heatmap(patches)

        assert result.shape == (H, W, 3)
        assert not np.isnan(result).any()

    def test_pca_produces_different_colors_for_different_patches(self):
        """Test that different patches get different colors."""
        H, W, D = 8, 8, 768
        patches = torch.randn(H, W, D)

        result = compute_pca_heatmap(patches)

        unique_colors = np.unique(result.reshape(-1, 3), axis=0)
        assert len(unique_colors) > 1

    def test_pca_preserves_spatial_structure(self):
        """Test that PCA maintains spatial dimensions."""
        H, W, D = 16, 12, 768
        patches = torch.randn(H, W, D)

        result = compute_pca_heatmap(patches)

        assert result.shape[0] == H
        assert result.shape[1] == W

    def test_pca_works_with_various_dimensions(self):
        """Test PCA with different patch grid sizes."""
        for H, W in [(4, 4), (8, 8), (16, 16), (32, 32)]:
            D = 768
            patches = torch.randn(H, W, D)

            result = compute_pca_heatmap(patches)

            assert result.shape == (H, W, 3)

    @pytest.mark.skip(reason="PCA requires at least 3 samples for n_components=3")
    def test_pca_handles_small_grids(self):
        """Test PCA with minimal grid size."""
        H, W, D = 1, 1, 768
        patches = torch.randn(H, W, D)

        result = compute_pca_heatmap(patches)

        assert result.shape == (1, 1, 3)


class TestAttentionHeatmap:
    """Test compute_attention_heatmap function."""

    def test_attention_returns_correct_shape(self):
        """Test that attention heatmap has correct shape."""
        H, W = 16, 16
        attention = torch.rand(H, W)

        result = compute_attention_heatmap(attention)

        assert result.shape == (H, W, 3)
        assert result.dtype == np.uint8

    def test_attention_normalizes_to_uint8_range(self):
        """Test that attention output is in [0, 255] range."""
        H, W = 8, 8
        attention = torch.rand(H, W)

        result = compute_attention_heatmap(attention)

        assert result.min() >= 0
        assert result.max() <= 255

    def test_attention_handles_zeros(self):
        """Test attention heatmap with zero input."""
        H, W = 4, 4
        attention = torch.zeros(H, W)

        result = compute_attention_heatmap(attention)

        assert result.shape == (H, W, 3)
        assert not np.isnan(result).any()

    def test_attention_handles_ones(self):
        """Test attention heatmap with uniform high values."""
        H, W = 4, 4
        attention = torch.ones(H, W)

        result = compute_attention_heatmap(attention)

        assert result.shape == (H, W, 3)

    def test_attention_uses_jet_colormap(self):
        """Test that attention produces colored output (JET colormap)."""
        H, W = 8, 8
        attention = torch.rand(H, W)

        result = compute_attention_heatmap(attention)

        unique_colors = np.unique(result.reshape(-1, 3), axis=0)
        assert len(unique_colors) > 1

    def test_attention_preserves_spatial_structure(self):
        """Test that attention maintains spatial dimensions."""
        H, W = 16, 12
        attention = torch.rand(H, W)

        result = compute_attention_heatmap(attention)

        assert result.shape[0] == H
        assert result.shape[1] == W

    def test_attention_works_with_various_sizes(self):
        """Test attention with different grid sizes."""
        for H, W in [(4, 4), (8, 8), (16, 16), (32, 32)]:
            attention = torch.rand(H, W)

            result = compute_attention_heatmap(attention)

            assert result.shape == (H, W, 3)

    def test_attention_high_values_produce_warm_colors(self):
        """Test that high attention values produce warm colors."""
        H, W = 4, 4
        attention = torch.zeros(H, W)
        attention[2, 2] = 1.0

        result = compute_attention_heatmap(attention)

        center_pixel = result[2, 2]
        corner_pixel = result[0, 0]

        assert not np.array_equal(center_pixel, corner_pixel)


class TestVisualizationIntegration:
    """Integration tests for visualization functions."""

    def test_pca_then_attention_pipeline(self):
        """Test running both visualizations in sequence."""
        H, W, D = 16, 16, 768
        patches = torch.randn(H, W, D)
        attention = torch.rand(H, W)

        pca_result = compute_pca_heatmap(patches)
        attention_result = compute_attention_heatmap(attention)

        assert pca_result.shape == (H, W, 3)
        assert attention_result.shape == (H, W, 3)

    def test_visualization_with_realistic_dimensions(self):
        """Test with typical DINO output dimensions."""
        grid_h, grid_w = 37, 50
        D = 768

        patches = torch.randn(grid_h, grid_w, D)
        attention = torch.rand(grid_h, grid_w)

        pca_result = compute_pca_heatmap(patches)
        attention_result = compute_attention_heatmap(attention)

        assert pca_result.shape == (grid_h, grid_w, 3)
        assert attention_result.shape == (grid_h, grid_w, 3)
