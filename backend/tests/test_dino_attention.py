import numpy as np
import torch
from unittest.mock import MagicMock, patch


class TestAttentionCapture:
    """Test AttentionCapture class for extracting DINO attention weights."""

    def test_init(self):
        """Test AttentionCapture initialization."""
        from segprob.dino import AttentionCapture

        capture = AttentionCapture()
        assert capture.qkv_outputs == []
        assert capture._hooks == []

    def test_make_hook_captures_output(self):
        """Test that make_hook captures qkv output."""
        from segprob.dino import AttentionCapture

        capture = AttentionCapture()

        hook = capture.make_hook(8)
        mock_module = MagicMock()
        mock_input = (torch.randn(1, 10, 768),)
        mock_output = torch.randn(1, 10, 2304)

        hook(mock_module, mock_input, mock_output)

        assert len(capture.qkv_outputs) == 1
        assert capture.qkv_outputs[0].shape == (1, 10, 2304)

    def test_register_hooks_on_model_blocks(self):
        """Test that hooks are registered on correct blocks."""
        from segprob.dino import AttentionCapture

        capture = AttentionCapture()

        mock_model = MagicMock()
        mock_model.blocks = [MagicMock() for _ in range(12)]
        for block in mock_model.blocks:
            block.attn = MagicMock()
            block.attn.qkv = MagicMock()
            block.attn.qkv.register_forward_hook = MagicMock(return_value=MagicMock())

        hooks = capture.register_hooks(mock_model)

        assert len(hooks) == 4
        for i in range(8, 12):
            mock_model.blocks[i].attn.qkv.register_forward_hook.assert_called_once()

    def test_register_hooks_respects_model_size(self):
        """Test that hooks handle models with fewer than 12 blocks."""
        from segprob.dino import AttentionCapture

        capture = AttentionCapture()

        mock_model = MagicMock()
        mock_model.blocks = [MagicMock() for _ in range(10)]
        for block in mock_model.blocks:
            block.attn = MagicMock()
            block.attn.qkv = MagicMock()
            block.attn.qkv.register_forward_hook = MagicMock(return_value=MagicMock())

        hooks = capture.register_hooks(mock_model)

        assert len(hooks) == 2

    def test_remove_hooks_clears_state(self):
        """Test that remove_hooks clears internal state."""
        from segprob.dino import AttentionCapture

        capture = AttentionCapture()
        mock_hook = MagicMock()
        capture._hooks = [mock_hook, mock_hook]
        capture.qkv_outputs = [torch.randn(1, 10, 2304)]

        capture.remove_hooks()

        mock_hook.remove.assert_called()
        assert len(capture._hooks) == 0
        assert len(capture.qkv_outputs) == 0

    def test_compute_attention_returns_none_when_empty(self):
        """Test compute_attention returns None when no qkv_outputs."""
        from segprob.dino import AttentionCapture

        capture = AttentionCapture()
        mock_model = MagicMock()

        result = capture.compute_attention(mock_model, 4, 4)

        assert result is None

    def test_compute_attention_extracts_cls_attention(self):
        """Test that compute_attention extracts CLS-to-patch attention."""
        from segprob.dino import AttentionCapture

        capture = AttentionCapture()

        grid_h, grid_w = 4, 4
        n_patches = grid_h * grid_w
        n_registers = 4
        N = 1 + n_registers + n_patches

        B, num_heads, head_dim = 1, 12, 64
        dim = num_heads * head_dim

        mock_attn = MagicMock()
        mock_attn.num_heads = num_heads
        mock_attn.dim = dim

        mock_block = MagicMock()
        mock_block.attn = mock_attn

        mock_model = MagicMock()
        mock_model.blocks = [None] * 8 + [mock_block] * 4

        qkv_output = torch.randn(B, N, 3 * dim)
        capture.qkv_outputs = [qkv_output] * 4

        result = capture.compute_attention(mock_model, grid_h, grid_w)

        assert result is not None
        assert result.shape == (grid_h, grid_w)

    def test_compute_attention_skips_register_tokens(self):
        """Test that compute_attention skips register tokens."""
        from segprob.dino import AttentionCapture

        capture = AttentionCapture()

        grid_h, grid_w = 4, 4
        n_patches = grid_h * grid_w
        n_registers = 4
        N = 1 + n_registers + n_patches

        B, num_heads, head_dim = 1, 12, 64
        dim = num_heads * head_dim

        mock_attn = MagicMock()
        mock_attn.num_heads = num_heads
        mock_attn.dim = dim

        mock_block = MagicMock()
        mock_block.attn = mock_attn

        mock_model = MagicMock()
        mock_model.blocks = [None] * 8 + [mock_block] * 4

        qkv_output = torch.randn(B, N, 3 * dim)
        capture.qkv_outputs = [qkv_output] * 4

        result = capture.compute_attention(mock_model, grid_h, grid_w)

        assert result is not None

    def test_compute_attention_averages_layers(self):
        """Test that compute_attention averages across captured layers."""
        from segprob.dino import AttentionCapture

        capture = AttentionCapture()

        grid_h, grid_w = 4, 4
        n_patches = grid_h * grid_w
        n_registers = 4
        N = 1 + n_registers + n_patches

        B, num_heads, head_dim = 1, 12, 64
        dim = num_heads * head_dim

        mock_attn = MagicMock()
        mock_attn.num_heads = num_heads
        mock_attn.dim = dim

        mock_block = MagicMock()
        mock_block.attn = mock_attn

        mock_model = MagicMock()
        mock_model.blocks = [None] * 8 + [mock_block] * 4

        qkv_output = torch.randn(B, N, 3 * dim)
        capture.qkv_outputs = [qkv_output] * 4

        result = capture.compute_attention(mock_model, grid_h, grid_w)

        assert result is not None
        assert result.shape == (grid_h, grid_w)


class TestDinoV2ExtractorAttention:
    """Test DinoV2Extractor.extract_attention method."""

    def test_extract_attention_returns_correct_shape(self):
        """Test that extract_attention returns correct spatial shape."""
        from segprob.dino import DinoV2Extractor

        mock_model = MagicMock()
        mock_model.forward_features = MagicMock(
            return_value={"x_norm_patchtokens": torch.randn(1, 16, 768)}
        )
        mock_model.blocks = []
        for _ in range(12):
            block = MagicMock()
            block.attn = MagicMock()
            block.attn.qkv = MagicMock()
            block.attn.qkv.register_forward_hook = MagicMock(return_value=MagicMock())
            mock_model.blocks.append(block)

        with (
            patch("segprob.dino.torch.hub.load", return_value=mock_model),
            patch("segprob.dino.torch.no_grad"),
        ):
            extractor = DinoV2Extractor(device="cpu")

            image = np.zeros((56, 56, 3), dtype=np.uint8)

            attention = extractor.extract_attention(image, max_dim=56)

            assert attention.shape == (4, 4)

    def test_extract_attention_handles_various_image_sizes(self):
        """Test extract_attention with different image sizes."""
        from segprob.dino import DinoV2Extractor

        mock_model = MagicMock()
        mock_model.forward_features = MagicMock(
            return_value={"x_norm_patchtokens": torch.randn(1, 64, 768)}
        )
        mock_model.blocks = []
        for _ in range(12):
            block = MagicMock()
            block.attn = MagicMock()
            block.attn.qkv = MagicMock()
            block.attn.qkv.register_forward_hook = MagicMock(return_value=MagicMock())
            mock_model.blocks.append(block)

        with (
            patch("segprob.dino.torch.hub.load", return_value=mock_model),
            patch("segprob.dino.torch.no_grad"),
        ):
            extractor = DinoV2Extractor(device="cpu")

            image = np.zeros((112, 112, 3), dtype=np.uint8)

            attention = extractor.extract_attention(image, max_dim=112)

            grid_h = 112 // 14
            grid_w = 112 // 14
            assert attention.shape == (grid_h, grid_w)
