import numpy as np
import pytest
from PIL import Image

from app.services.segmenter import add_bboxes_to_mask


class TestAddBboxesToMask:
    def _make_mask(self, height, width, segments):
        mask = np.zeros((height, width), dtype=np.uint8)
        for seg_id, (y1, x1, y2, x2) in segments.items():
            mask[y1:y2, x1:x2] = seg_id
        return mask

    def test_returns_colorized_when_threshold_exceeded(self):
        mask = self._make_mask(100, 100, {1: (0, 0, 10, 10), 2: (10, 10, 20, 20)})
        colorized = np.zeros((100, 100, 3), dtype=np.uint8)
        result = add_bboxes_to_mask(mask, colorized, threshold=1)
        np.testing.assert_array_equal(result, colorized)

    def test_returns_colorized_when_no_segments(self):
        mask = np.zeros((50, 50), dtype=np.uint8)
        colorized = np.zeros((50, 50, 3), dtype=np.uint8)
        result = add_bboxes_to_mask(mask, colorized)
        np.testing.assert_array_equal(result, colorized)

    def test_draws_bboxes_for_single_segment(self):
        mask = self._make_mask(50, 50, {1: (5, 5, 15, 15)})
        colorized = np.zeros((50, 50, 3), dtype=np.uint8)
        result = add_bboxes_to_mask(mask, colorized)
        assert result.shape == (50, 50, 3)
        assert result.dtype == np.uint8
        assert np.any(result != colorized)

    def test_draws_bboxes_for_multiple_segments(self):
        mask = self._make_mask(
            100,
            100,
            {
                1: (0, 0, 20, 20),
                2: (30, 30, 50, 50),
                3: (60, 60, 80, 80),
            },
        )
        colorized = np.zeros((100, 100, 3), dtype=np.uint8)
        result = add_bboxes_to_mask(mask, colorized)
        assert result.shape == (100, 100, 3)
        assert np.any(result != colorized)

    def test_respects_threshold(self):
        mask = self._make_mask(
            100,
            100,
            {
                1: (0, 0, 10, 10),
                2: (10, 10, 20, 20),
                3: (20, 20, 30, 30),
            },
        )
        colorized = np.zeros((100, 100, 3), dtype=np.uint8)
        result_no_limit = add_bboxes_to_mask(mask, colorized, threshold=-1)
        result_limited = add_bboxes_to_mask(mask, colorized, threshold=2)
        np.testing.assert_array_equal(result_limited, colorized)
        assert np.any(result_no_limit != colorized)

    def test_returns_rgb_array(self):
        mask = self._make_mask(50, 50, {1: (10, 10, 30, 30)})
        colorized = np.zeros((50, 50, 3), dtype=np.uint8)
        result = add_bboxes_to_mask(mask, colorized)
        assert result.shape[2] == 3

    def test_draws_bboxes_for_disconnected_regions(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[5:15, 5:15] = 1
        mask[50:60, 50:60] = 1
        colorized = np.zeros((100, 100, 3), dtype=np.uint8)
        result = add_bboxes_to_mask(mask, colorized)
        assert result.shape == (100, 100, 3)
        assert np.any(result != colorized)

    def test_single_region_vs_two_regions_same_segment(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[0:10, 0:10] = 1
        mask[0:10, 50:60] = 1
        colorized = np.zeros((100, 100, 3), dtype=np.uint8)
        result = add_bboxes_to_mask(mask, colorized)
        diff_pixels = np.sum(result != colorized)
        mask_single = np.zeros((100, 100), dtype=np.uint8)
        mask_single[0:10, 0:60] = 1
        result_single = add_bboxes_to_mask(mask_single, colorized.copy())
        diff_single = np.sum(result_single != colorized)
        assert diff_pixels != diff_single
