import numpy as np
import torch.nn.functional as F
from torch import Tensor
from segprob.config import SegmentationConfig
from segprob.dino import DinoV2Extractor


class FeatureExtractor:
    def __init__(self, config: SegmentationConfig) -> None:
        self.config = config
        self.dino: DinoV2Extractor | None = None
        if config.use_dino:
            self.dino = DinoV2Extractor(config.dino_model, config.device)

    def extract(self, image: np.ndarray) -> Tensor:
        max_dim = getattr(self.config, "dino_max_dim", 1920)
        patches = self.dino.extract_patch_tokens(image, max_dim=max_dim).to(
            self.config.device
        )

        patches = F.normalize(patches, p=2, dim=-1)

        return patches

    def extract_with_attention(self, image: np.ndarray) -> tuple[Tensor, Tensor]:
        max_dim = getattr(self.config, "dino_max_dim", 1920)
        patches = self.dino.extract_patch_tokens(image, max_dim=max_dim).to(
            self.config.device
        )
        attention = self.dino.extract_attention(image, max_dim=max_dim).to(
            self.config.device
        )

        patches = F.normalize(patches, p=2, dim=-1)

        return patches, attention
