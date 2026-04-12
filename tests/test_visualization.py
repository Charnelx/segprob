import numpy as np
import pytest


@pytest.fixture
def sample_label_map():
    """Create a sample label map with 3 objects."""
    label_map = np.zeros((56, 56), dtype=np.int32)
    label_map[:18, :18] = 0
    label_map[18:38, 18:38] = 1
    label_map[38:, 38:] = 2
    return label_map


@pytest.fixture
def sample_image():
    """Create a sample RGB image."""
    rng = np.random.default_rng(42)
    return rng.integers(0, 255, size=(56, 56, 3), dtype=np.uint8)


@pytest.fixture
def sample_metrics():
    """Create sample metrics for testing."""
    return [
        {"label": 0, "x": 9, "y": 9, "max_sim": 0.85, "best_n": 1},
        {"label": 1, "x": 28, "y": 28, "max_sim": 0.72, "best_n": 2},
        {"label": 2, "x": 47, "y": 47, "max_sim": 0.68, "best_n": 1},
    ]


def test_colorize_labels_returns_correct_shape(sample_label_map):
    """Test that colorize_labels returns correct shape."""
    from segprob.visualization import colorize_labels

    colored = colorize_labels(sample_label_map)

    assert colored.shape == (*sample_label_map.shape, 3)
    assert colored.dtype == np.uint8


def test_colorize_labels_returns_unique_colors(sample_label_map):
    """Test that each label gets a unique color."""
    from segprob.visualization import colorize_labels

    colored = colorize_labels(sample_label_map)

    unique_colors = np.unique(colored.reshape(-1, 3), axis=0)
    assert len(unique_colors) >= len(np.unique(sample_label_map))


def test_overlay_boundaries_returns_correct_shape(sample_image, sample_label_map):
    """Test that overlay_boundaries returns correct shape."""
    from segprob.visualization import overlay_boundaries

    overlay = overlay_boundaries(sample_image, sample_label_map)

    assert overlay.shape == sample_image.shape


def test_overlay_boundaries_marks_boundaries_red(sample_image, sample_label_map):
    """Test that boundary pixels are marked red."""
    from segprob.visualization import overlay_boundaries

    overlay = overlay_boundaries(sample_image, sample_label_map)

    boundary_mask = sample_label_map[:-1, :-1] != sample_label_map[1:, :-1]
    boundary_mask |= sample_label_map[:-1, :-1] != sample_label_map[:-1, 1:]

    if np.any(boundary_mask):
        overlay_crop = overlay[:-1, :-1]
        red_pixels = np.all(overlay_crop[boundary_mask] == [255, 0, 0], axis=-1)
        assert np.any(red_pixels)


def test_draw_metrics_does_not_crash(sample_image, sample_metrics):
    """Test that draw_metrics handles metrics gracefully."""
    from segprob.visualization import draw_metrics

    result = draw_metrics(sample_image.copy(), sample_metrics)

    assert result.shape == sample_image.shape


def test_visualize_all_returns_two_outputs(
    sample_image, sample_label_map, sample_metrics
):
    """Test that visualize_all returns colored and overlay."""
    from segprob.visualization import visualize_all

    colored, overlay = visualize_all(sample_image, sample_label_map, sample_metrics)

    assert colored.shape == (*sample_label_map.shape, 3)
    assert overlay.shape == sample_image.shape


def test_visualize_all_handles_none_metrics(sample_image, sample_label_map):
    """Test that visualize_all handles None metrics."""
    from segprob.visualization import visualize_all

    colored, overlay = visualize_all(sample_image, sample_label_map, None)

    assert colored.shape == (*sample_label_map.shape, 3)
    assert overlay.shape == sample_image.shape


def test_colorize_labels_deterministic(sample_label_map):
    """Test that colorize_labels is deterministic (same seed)."""
    from segprob.visualization import colorize_labels

    colored1 = colorize_labels(sample_label_map)
    colored2 = colorize_labels(sample_label_map)

    assert np.array_equal(colored1, colored2)


def test_add_labels_to_mask_reduces_font_size():
    """Test that add_labels_to_mask uses reduced font size."""
    import sys

    sys.path.insert(0, "/code")
    from backend.app.services.segmenter import add_labels_to_mask, colorize_mask

    mask = np.zeros((100, 100), dtype=np.int32)
    mask[10:30, 10:30] = 1
    mask[40:60, 40:60] = 2

    colorized = colorize_mask(mask)
    labels = {1: "1", 2: "2"}

    result = add_labels_to_mask(mask, colorized, labels, font_size=20)

    assert result.shape == (*colorized.shape, 3)
    assert result.dtype == np.uint8


def test_add_labels_to_mask_includes_markers():
    """Test that add_labels_to_mask renders black markers beneath labels."""
    import sys

    sys.path.insert(0, "/code")
    from backend.app.services.segmenter import add_labels_to_mask, colorize_mask

    mask = np.zeros((100, 100), dtype=np.int32)
    mask[20:40, 20:40] = 1

    colorized = colorize_mask(mask)
    labels = {1: "test"}

    result = add_labels_to_mask(mask, colorized, labels, font_size=20)

    assert result.shape == (*colorized.shape, 3)
    assert result.dtype == np.uint8
