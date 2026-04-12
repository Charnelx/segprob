import numpy as np
import pytest
from PIL import Image

from app.api.export import mask_to_bboxes, mask_to_contours, draw_bboxes_on_image


class TestMaskToBboxes:
    def test_single_segment(self):
        mask = np.zeros((50, 50), dtype=np.uint8)
        mask[10:20, 5:15] = 1
        bboxes = mask_to_bboxes(mask)
        assert len(bboxes) == 1
        assert bboxes[0] == [5, 10, 10, 10]

    def test_multiple_segments(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[0:10, 0:10] = 1
        mask[20:30, 20:30] = 2
        mask[50:60, 50:60] = 3
        bboxes = mask_to_bboxes(mask)
        assert len(bboxes) == 3
        assert bboxes[0] == [0, 0, 10, 10]
        assert bboxes[1] == [20, 20, 10, 10]
        assert bboxes[2] == [50, 50, 10, 10]

    def test_empty_mask(self):
        mask = np.zeros((50, 50), dtype=np.uint8)
        bboxes = mask_to_bboxes(mask)
        assert len(bboxes) == 0

    def test_bbox_format_is_x_y_w_h(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[15:25, 10:20] = 1
        bboxes = mask_to_bboxes(mask)
        x, y, w, h = bboxes[0]
        assert x == 10
        assert y == 15
        assert w == 10
        assert h == 10


class TestMaskToContours:
    def test_returns_contours_for_segment(self):
        mask = np.zeros((50, 50), dtype=np.uint8)
        mask[10:20, 10:20] = 1
        contours = mask_to_contours(mask, 1)
        assert len(contours) >= 1
        assert len(contours[0]) > 0

    def test_excludes_tiny_contours(self):
        mask = np.zeros((50, 50), dtype=np.uint8)
        mask[10, 10] = 1
        mask[10, 11] = 1
        contours = mask_to_contours(mask, 1)
        assert len(contours) == 0

    def test_returns_empty_for_nonexistent_segment(self):
        mask = np.zeros((50, 50), dtype=np.uint8)
        mask[10:20, 10:20] = 1
        contours = mask_to_contours(mask, 5)
        assert len(contours) == 0

    def test_contour_format_is_flat_xy_list(self):
        mask = np.zeros((50, 50), dtype=np.uint8)
        mask[10:20, 10:20] = 1
        contours = mask_to_contours(mask, 1)
        assert len(contours) >= 1
        polygon = contours[0]
        assert len(polygon) % 2 == 0
        assert all(isinstance(v, (int, float)) for v in polygon)


class TestDrawBboxesOnImage:
    def _make_mask(self, height, width, segments):
        mask = np.zeros((height, width), dtype=np.uint8)
        for seg_id, (y1, x1, y2, x2) in segments.items():
            mask[y1:y2, x1:x2] = seg_id
        return mask

    def test_returns_png_bytes(self):
        mask = self._make_mask(50, 50, {1: (5, 5, 15, 15)})
        image = Image.new("RGB", (50, 50), color="white")
        result = draw_bboxes_on_image(image, mask)
        assert isinstance(result, bytes)
        assert len(result) > 0

    def test_returns_empty_when_threshold_exceeded(self):
        mask = self._make_mask(50, 50, {1: (5, 5, 15, 15)})
        image = Image.new("RGB", (50, 50), color="white")
        result = draw_bboxes_on_image(image, mask, threshold=0)
        assert result == b""

    def test_draws_bboxes_for_disconnected_regions(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[5:15, 5:15] = 1
        mask[50:60, 50:60] = 1
        image = Image.new("RGB", (100, 100), color="white")
        result = draw_bboxes_on_image(image, mask)
        assert isinstance(result, bytes)
        assert len(result) > 0
