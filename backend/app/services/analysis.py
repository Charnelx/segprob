import io
from typing import Any, Dict

import numpy as np
from PIL import Image

from segprob.config import SegmentationConfig
from segprob.features import FeatureExtractor
from segprob.visualization import compute_pca_heatmap, compute_attention_heatmap

from ..services.storage import StorageService


class AnalysisService:
    def __init__(self):
        self.extractor = None

    def get_extractor(self, config: SegmentationConfig) -> FeatureExtractor:
        return FeatureExtractor(config)

    def analyze_image(
        self, image_path: str, config: SegmentationConfig
    ) -> tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        extractor = self.get_extractor(config)

        image = np.array(Image.open(image_path))

        patches, attention = extractor.extract_with_attention(image)

        pca_heatmap = compute_pca_heatmap(patches)
        attention_heatmap = compute_attention_heatmap(attention)

        metadata = {
            "patch_grid_h": patches.shape[0],
            "patch_grid_w": patches.shape[1],
            "attention_grid_h": attention.shape[0],
            "attention_grid_w": attention.shape[1],
        }

        return pca_heatmap, attention_heatmap, metadata

    def save_analysis(
        self,
        project_id: str,
        image_id: str,
        pca_heatmap: np.ndarray,
        attention_heatmap: np.ndarray,
        metadata: Dict[str, Any],
        duration_seconds: float,
    ) -> Dict[str, str]:
        pca_img = Image.fromarray(pca_heatmap)
        pca_bytes = io.BytesIO()
        pca_img.save(pca_bytes, format="PNG")
        pca_path = StorageService.store_analysis(
            project_id, image_id, "pca", pca_bytes.getvalue()
        )

        attention_img = Image.fromarray(attention_heatmap)
        attention_bytes = io.BytesIO()
        attention_img.save(attention_bytes, format="PNG")
        attention_path = StorageService.store_analysis(
            project_id, image_id, "attention", attention_bytes.getvalue()
        )

        return {
            "pca_path": pca_path,
            "attention_path": attention_path,
        }
