import io
import json
import logging
import sqlite3
import time
from typing import Any, Dict, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation, center_of_mass

from segprob.config import SegmentationConfig
from segprob.segmenter import ProbabilisticSegmenter

from ..services.database import get_db_connection
from ..services.storage import StorageService

logger = logging.getLogger(__name__)


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    from matplotlib import cm
    import numpy as np

    num_segments = int(mask.max()) + 1
    colorized = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)

    turbo = cm.get_cmap("turbo")
    for seg_id in range(0, num_segments):
        normalized_id = seg_id / max(num_segments - 1, 1)
        color = turbo(normalized_id)
        segment_mask = mask == seg_id
        colorized[segment_mask, :] = (np.array(color[:3]) * 255).astype(np.uint8)

    return colorized


def get_segment_centroids(mask: np.ndarray) -> Dict[int, Tuple[float, float]]:
    centroids = {}
    for segment_id in range(0, int(mask.max()) + 1):
        segment_mask = mask == segment_id
        if not segment_mask.any():
            continue
        coords = center_of_mass(segment_mask)
        y_centroid, x_centroid = coords[0], coords[1]

        ys, xs = np.where(segment_mask)
        distances = (ys - y_centroid) ** 2 + (xs - x_centroid) ** 2
        closest_idx = np.argmin(distances)
        y_closest, x_closest = ys[closest_idx], xs[closest_idx]

        centroids[segment_id] = (float(x_closest), float(y_closest))
    return centroids


def add_labels_to_mask(
    mask: np.ndarray, colorized: np.ndarray, labels: Dict[int, str], font_size: int = 20
) -> np.ndarray:
    if not labels:
        return colorized

    centroids = get_segment_centroids(mask)

    img = Image.fromarray(colorized).convert("RGBA")
    draw = ImageDraw.Draw(img)

    dynamic_font_size = max(font_size // 2, min(mask.shape[0], mask.shape[1]) // 32)

    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", dynamic_font_size
        )
    except Exception:
        try:
            font = ImageFont.truetype(
                "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf", dynamic_font_size
            )
        except Exception:
            font = ImageFont.load_default()

    marker_size = 8

    for segment_id, text in labels.items():
        if segment_id not in centroids:
            continue
        x, y = centroids[segment_id]

        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]

        x = max(text_width // 2, min(colorized.shape[1] - text_width // 2, int(x)))
        y = max(text_height // 2, min(colorized.shape[0] - text_height // 2, int(y)))

        marker_x = x - marker_size // 2
        marker_y = y + text_height // 2 + 2

        draw.rectangle(
            [
                marker_x,
                marker_y,
                marker_x + marker_size,
                marker_y + marker_size,
            ],
            fill=(0, 0, 0, 255),
        )

        draw.rectangle(
            [
                x - text_width // 2 - 2,
                y - text_height // 2 - 2,
                x + text_width // 2 + 2,
                y + text_height // 2 + 2,
            ],
            fill=(0, 0, 0, 180),
        )
        draw.text(
            (x - text_width // 2, y - text_height // 2),
            text,
            fill=(255, 255, 255, 255),
            font=font,
        )

    return np.array(img.convert("RGB"))


def add_bboxes_to_mask(
    mask: np.ndarray, colorized: np.ndarray, threshold: int = -1
) -> np.ndarray:
    num_segments = int(mask.max()) + 1
    if threshold >= 0 and num_segments > threshold:
        return colorized

    from matplotlib import cm
    from scipy.ndimage import label

    turbo = cm.get_cmap("turbo")
    img = Image.fromarray(colorized).convert("RGBA")
    draw = ImageDraw.Draw(img)

    dynamic_font_size = max(10, min(mask.shape[0], mask.shape[1]) // 40)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", dynamic_font_size
        )
    except Exception:
        font = ImageFont.load_default()

    for seg_id in range(1, num_segments):
        seg_mask = (mask == seg_id).astype(np.uint8)
        if not seg_mask.any():
            continue

        labeled, n_components = label(seg_mask)

        color = turbo(seg_id / max(num_segments - 1, 1))
        r, g, b = int(color[0] * 255), int(color[1] * 255), int(color[2] * 255)

        for comp_id in range(1, n_components + 1):
            comp_mask = labeled == comp_id
            rows, cols = np.where(comp_mask)
            x_min, y_min = int(cols.min()), int(rows.min())
            x_max, y_max = int(cols.max()), int(rows.max())

            draw.rectangle(
                [x_min - 2, y_min - 2, x_max + 2, y_max + 2],
                outline=(0, 0, 0, 100),
                width=4,
            )
            draw.rectangle(
                [x_min, y_min, x_max, y_max],
                outline=(r, g, b, 255),
                width=2,
            )

            label_text = str(seg_id)
            text_bbox = draw.textbbox((0, 0), label_text, font=font)
            tw = text_bbox[2] - text_bbox[0]
            th = text_bbox[3] - text_bbox[1]
            lx, ly = x_min + 3, y_min + 3

            draw.rectangle(
                [lx - 2, ly - 2, lx + tw + 2, ly + th + 2],
                fill=(0, 0, 0, 180),
            )
            draw.text((lx, ly), label_text, fill=(255, 255, 255, 255), font=font)

    return np.array(img.convert("RGB"))


class SegmentationService:
    def __init__(self):
        self.segmenter = None

    def get_segmenter(self, config: SegmentationConfig) -> ProbabilisticSegmenter:
        return ProbabilisticSegmenter(config)

    def segment_image(
        self,
        image_path: str,
        config: SegmentationConfig,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], Dict[int, float]]:
        segmenter = self.get_segmenter(config)

        # Load image from path
        image = np.array(Image.open(image_path))

        # Segment the image - returns (label_map, metrics)
        label_map, metrics = segmenter.segment(image)

        # DEBUG: Log segmentation result
        unique_labels = np.unique(label_map)
        logger.debug(
            "label_map shape=%s, dtype=%s, unique=%s, num_segments=%s",
            label_map.shape,
            label_map.dtype,
            unique_labels.tolist(),
            len(unique_labels),
        )
        for label in unique_labels:
            count = int(np.sum(label_map == label))
            logger.debug(
                "label %s: %s pixels (%.1f%%)",
                label,
                count,
                count / label_map.size * 100,
            )

        # Create boundaries from label_map - detect edges between segments
        boundaries = np.zeros_like(label_map, dtype=np.uint8)
        # Mark pixels where adjacent segments differ
        boundaries[1:, :] |= label_map[1:, :] != label_map[:-1, :]
        boundaries[:, 1:] |= label_map[:, 1:] != label_map[:, :-1]
        # Dilate to 2 pixels thickness
        boundaries = binary_dilation(boundaries, iterations=1).astype(np.uint8) * 255

        # Extract metadata
        unique_labels = np.unique(label_map)
        num_segments = len(unique_labels)
        metadata = {
            "num_segments": num_segments,
            "eigengap_value": 0.0,
        }

        similarity_scores = {
            m["label"]: {"score": m["max_sim"], "best_n": m["best_n"]}
            for m in metrics
            if m["label"] > 0 and m["best_n"] is not None and m["best_n"] > 0
        }

        return label_map, boundaries, metadata, similarity_scores

    def save_results(
        self,
        project_id: str,
        image_id: str,
        mask: np.ndarray,
        boundaries: np.ndarray,
        metadata: Dict[str, Any],
        similarity_scores: Dict[int, float],
        duration_seconds: float,
        conn: sqlite3.Connection | None = None,
    ) -> Dict[str, str]:
        should_close = conn is None
        conn = conn or get_db_connection()
        cursor = conn.cursor()

        result_id = f"{image_id}_result"
        timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ")

        # DEBUG: Log mask before saving
        unique_vals = np.unique(mask)
        logger.debug(
            "mask shape=%s, dtype=%s, unique=%s, min=%s, max=%s, num_segments=%s",
            mask.shape,
            mask.dtype,
            unique_vals.tolist(),
            mask.min(),
            mask.max(),
            len(unique_vals),
        )

        mask_img = Image.fromarray(mask.astype(np.uint8))
        mask_bytes = io.BytesIO()
        mask_img.save(mask_bytes, format="PNG")
        mask_path = StorageService.store_mask(
            project_id, image_id, mask_bytes.getvalue()
        )

        boundary_img = Image.fromarray(boundaries.astype(np.uint8))
        boundary_bytes = io.BytesIO()
        boundary_img.save(boundary_bytes, format="PNG")
        boundary_path = StorageService.store_boundaries(
            project_id, image_id, boundary_bytes.getvalue()
        )

        # Store similarity scores in metadata
        metadata["similarity_scores"] = similarity_scores

        cursor.execute(
            """
        INSERT OR REPLACE INTO results
        (id, image_id, mask_path, boundaries_path, metadata_json, duration_seconds, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
            (
                result_id,
                image_id,
                mask_path,
                boundary_path,
                json.dumps(metadata),
                duration_seconds,
                timestamp,
            ),
        )

        cursor.execute(
            "UPDATE images SET status = 'completed', updated_at = ? WHERE id = ?",
            (timestamp, image_id),
        )

        conn.commit()
        if should_close:
            conn.close()

        return {
            "result_id": result_id,
            "mask_path": mask_path,
            "boundaries_path": boundary_path,
        }

    def save_error(
        self, image_id: str, error_message: str, conn: sqlite3.Connection | None = None
    ) -> None:
        should_close = conn is None
        conn = conn or get_db_connection()
        cursor = conn.cursor()

        timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ")

        cursor.execute(
            "UPDATE images SET status = 'failed', error_message = ?, updated_at = ? WHERE id = ?",
            (error_message, timestamp, image_id),
        )
        conn.commit()
        if should_close:
            conn.close()

    def extract_crops(
        self,
        image_path: str,
        project_id: str,
        image_id: str,
        mask: np.ndarray,
        num_segments: int,
    ) -> int:
        image = Image.open(image_path)
        image_np = np.array(image)

        crops_count = 0
        for segment_id in range(1, num_segments + 1):
            segment_mask = mask == segment_id
            if not segment_mask.any():
                continue

            rows = np.any(segment_mask, axis=1)
            cols = np.any(segment_mask, axis=0)
            y_min, y_max = np.where(rows)[0][[0, -1]]
            x_min, x_max = np.where(cols)[0][[0, -1]]

            crop = image_np[y_min : y_max + 1, x_min : x_max + 1]
            crop_mask = segment_mask[y_min : y_max + 1, x_min : x_max + 1]
            crop_with_mask = crop.copy()
            crop_with_mask[~crop_mask] = 0

            crop_img = Image.fromarray(crop_with_mask)
            crop_bytes = io.BytesIO()
            crop_img.save(crop_bytes, format="PNG")

            StorageService.store_crop(
                project_id, image_id, segment_id - 1, crop_bytes.getvalue()
            )
            crops_count += 1

        return crops_count

    def store_embeddings(
        self, image_id: str, result_id: str, embeddings: np.ndarray
    ) -> None:
        if embeddings.size == 0:
            return

        conn = get_db_connection()
        cursor = conn.cursor()

        for i in range(len(embeddings)):
            embedding = embeddings[i]
            cursor.execute(
                "INSERT INTO embeddings (result_id, image_id, embedding, partition_key) VALUES (?, ?, ?, ?)",
                (result_id, image_id, embedding.tobytes(), "default"),
            )

        conn.commit()
        conn.close()
