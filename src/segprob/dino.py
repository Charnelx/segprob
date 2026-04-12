import logging

import numpy as np
import torch
import torchvision.transforms as T
from torch import Tensor
from typing import List

logger = logging.getLogger(__name__)

logger.warning(
    "[WARNING] DINOv2 weights are licensed under CC-BY-NC (non-commercial). "
    "Ensure compliance before use."
)


class AttentionCapture:
    def __init__(self):
        self.qkv_outputs: List[Tensor] = []
        self._hooks = []

    def make_hook(self, layer_idx: int):
        def hook(module, input, output):
            self.qkv_outputs.append(output)

        return hook

    def register_hooks(self, model) -> List:
        hooks = []
        for i in range(8, 12):
            if i < len(model.blocks):
                hook = model.blocks[i].attn.qkv.register_forward_hook(self.make_hook(i))
                hooks.append(hook)
        self._hooks = hooks
        return hooks

    def remove_hooks(self):
        for hook in self._hooks:
            hook.remove()
        self._hooks = []
        self.qkv_outputs = []

    def compute_attention(self, model, grid_h: int, grid_w: int) -> Tensor | None:
        if not self.qkv_outputs:
            return None

        n_expected_patches = grid_h * grid_w
        attention_maps = []

        for i, qkv in enumerate(self.qkv_outputs):
            B, N, _ = qkv.shape
            attn_module = model.blocks[i + 8].attn
            num_heads = attn_module.num_heads
            head_dim = attn_module.dim // num_heads
            scale = head_dim**-0.5

            qkv = qkv.reshape(B, N, 3, num_heads, head_dim)
            q, k, v = qkv.unbind(2)

            q = q.transpose(1, 2)
            k = k.transpose(1, 2)

            attn = (q @ k.transpose(-2, -1)) * scale
            attn = attn.softmax(dim=-1)

            # N = 1 (CLS) + n_registers + n_patches
            # Skip register tokens: patches start at index 1 + n_registers
            n_registers = N - 1 - n_expected_patches
            cls_attn = attn[:, :, 0, 1 + n_registers :]  # (B, num_heads, n_patches)

            # Average across heads
            cls_attn = cls_attn.mean(dim=1)  # (B, n_patches)

            # Reshape to spatial grid
            cls_attn = cls_attn.reshape(B, grid_h, grid_w)
            attention_maps.append(cls_attn.squeeze(0))

        if attention_maps:
            return torch.stack(attention_maps, dim=0).mean(dim=0)
        return None


class DinoV2Extractor:
    def __init__(
        self, model_name: str = "dinov2_vitb14_reg", device: str = "gpu"
    ) -> None:
        self.device: str = device
        self.model = torch.hub.load("facebookresearch/dinov2", model_name)
        self.model.eval().to(device)
        self.patch_size: int = 14

    @torch.no_grad()
    def extract_patch_tokens(self, image: np.ndarray, max_dim: int = 1024) -> Tensor:
        h, w = image.shape[:2]

        # Calculate scaling factor to constrain the largest dimension
        scale = 1.0
        if max(h, w) > max_dim:
            scale = max_dim / float(max(h, w))

        new_h = int(h * scale)
        new_w = int(w * scale)

        # Snap to nearest multiples of the patch size (14)
        new_h = max(14, (new_h // 14) * 14)
        new_w = max(14, (new_w // 14) * 14)

        transform = T.Compose(
            [
                T.ToTensor(),
                T.Resize((new_h, new_w), antialias=True),
                T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )

        tensor = transform(image).unsqueeze(0).to(self.device)
        features = self.model.forward_features(tensor)["x_norm_patchtokens"]

        grid_h, grid_w = new_h // 14, new_w // 14
        features = features[0].reshape(grid_h, grid_w, -1)

        return features

    def extract_attention(self, image: np.ndarray, max_dim: int = 1024) -> Tensor:
        h, w = image.shape[:2]
        scale = 1.0
        if max(h, w) > max_dim:
            scale = max_dim / float(max(h, w))

        new_h = int(h * scale)
        new_w = int(w * scale)

        new_h = max(14, (new_h // 14) * 14)
        new_w = max(14, (new_w // 14) * 14)

        grid_h, grid_w = new_h // 14, new_w // 14

        capture = AttentionCapture()
        capture.register_hooks(self.model)

        transform = T.Compose(
            [
                T.ToTensor(),
                T.Resize((new_h, new_w), antialias=True),
                T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )

        tensor = transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            _ = self.model.forward_features(tensor)

        attention_map = capture.compute_attention(self.model, grid_h, grid_w)
        capture.remove_hooks()

        if attention_map is None:
            attention_map = torch.zeros((grid_h, grid_w), device=self.device)

        return attention_map
