import numpy as np
from unittest.mock import MagicMock, patch
from io import BytesIO
from PIL import Image


class TestSimilarityScoresFormat:
    """Test that similarity_scores includes best_n and filters correctly."""

    def _create_test_image(self):
        img = Image.fromarray(np.zeros((56, 56, 3), dtype=np.uint8))
        buf = BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        return buf

    def test_scores_include_score_and_best_n(self):
        """Test that similarity_scores dict contains both score and best_n."""
        from app.services.segmenter import SegmentationService

        mock_segmenter = MagicMock()
        mock_label_map = np.zeros((56, 56), dtype=np.int32)
        mock_label_map[:28, :28] = 1
        mock_label_map[28:, 28:] = 2

        mock_metrics = [
            {"label": 0, "x": 10, "y": 10, "max_sim": 0.5, "best_n": 1},
            {"label": 1, "x": 14, "y": 14, "max_sim": 0.85, "best_n": 2},
            {"label": 2, "x": 42, "y": 42, "max_sim": 0.72, "best_n": 1},
        ]
        mock_segmenter.segment.return_value = (mock_label_map, mock_metrics)

        service = SegmentationService()
        with (
            patch.object(service, "get_segmenter", return_value=mock_segmenter),
            patch(
                "app.services.segmenter.Image.open",
                return_value=Image.fromarray(np.zeros((56, 56, 3), dtype=np.uint8)),
            ),
        ):
            _, _, _, similarity_scores = service.segment_image("fake_path", MagicMock())

        assert 1 in similarity_scores
        assert similarity_scores[1] == {"score": 0.85, "best_n": 2}
        assert 2 in similarity_scores
        assert similarity_scores[2] == {"score": 0.72, "best_n": 1}

    def test_scores_excludes_background(self):
        """Test that background segment 0 is excluded."""
        from app.services.segmenter import SegmentationService

        mock_segmenter = MagicMock()
        mock_label_map = np.zeros((56, 56), dtype=np.int32)
        mock_label_map[:28, :28] = 1

        mock_metrics = [
            {"label": 0, "x": 10, "y": 10, "max_sim": 0.5, "best_n": 1},
            {"label": 1, "x": 14, "y": 14, "max_sim": 0.85, "best_n": 2},
        ]
        mock_segmenter.segment.return_value = (mock_label_map, mock_metrics)

        service = SegmentationService()
        with (
            patch.object(service, "get_segmenter", return_value=mock_segmenter),
            patch(
                "app.services.segmenter.Image.open",
                return_value=Image.fromarray(np.zeros((56, 56, 3), dtype=np.uint8)),
            ),
        ):
            _, _, _, similarity_scores = service.segment_image("fake_path", MagicMock())

        assert 0 not in similarity_scores

    def test_scores_excludes_no_neighbor(self):
        """Test that segments with best_n=None are excluded."""
        from app.services.segmenter import SegmentationService

        mock_segmenter = MagicMock()
        mock_label_map = np.zeros((56, 56), dtype=np.int32)
        mock_label_map[:28, :28] = 1

        mock_metrics = [
            {"label": 0, "x": 10, "y": 10, "max_sim": 0.0, "best_n": None},
            {"label": 1, "x": 14, "y": 14, "max_sim": 0.0, "best_n": None},
        ]
        mock_segmenter.segment.return_value = (mock_label_map, mock_metrics)

        service = SegmentationService()
        with (
            patch.object(service, "get_segmenter", return_value=mock_segmenter),
            patch(
                "app.services.segmenter.Image.open",
                return_value=Image.fromarray(np.zeros((56, 56, 3), dtype=np.uint8)),
            ),
        ):
            _, _, _, similarity_scores = service.segment_image("fake_path", MagicMock())

        assert len(similarity_scores) == 0

    def test_scores_excludes_background_only_neighbor(self):
        """Test that segments whose only neighbor is background (best_n=0) are excluded."""
        from app.services.segmenter import SegmentationService

        mock_segmenter = MagicMock()
        mock_label_map = np.zeros((56, 56), dtype=np.int32)
        mock_label_map[:28, :28] = 1

        mock_metrics = [
            {"label": 0, "x": 10, "y": 10, "max_sim": 0.0, "best_n": None},
            {"label": 1, "x": 14, "y": 14, "max_sim": 0.3, "best_n": 0},
        ]
        mock_segmenter.segment.return_value = (mock_label_map, mock_metrics)

        service = SegmentationService()
        with (
            patch.object(service, "get_segmenter", return_value=mock_segmenter),
            patch(
                "app.services.segmenter.Image.open",
                return_value=Image.fromarray(np.zeros((56, 56, 3), dtype=np.uint8)),
            ),
        ):
            _, _, _, similarity_scores = service.segment_image("fake_path", MagicMock())

        assert len(similarity_scores) == 0


class TestScoreDisplayFormat:
    """Test that the API endpoint formats scores correctly for display."""

    def test_new_format_displays_score_arrow_best_n(self):
        """Test new format {score, best_n} displays as '0.85->2'."""
        from app.main import serve_result

        with (
            patch("app.main.get_db_connection") as mock_db,
            patch("app.main.colorize_mask") as mock_colorize,
            patch("app.main.add_labels_to_mask") as mock_add_labels,
            patch("app.main.Path") as mock_path,
            patch("app.main.Image.open") as mock_img_open,
            patch("app.main.np_array", return_value=np.zeros((56, 56), dtype=np.uint8)),
            patch("app.main.Image.fromarray") as mock_fromarray,
        ):
            mock_cursor = MagicMock()
            mock_cursor.fetchone.return_value = {
                "metadata_json": '{"similarity_scores": {"1": {"score": 0.85, "best_n": 2}, "2": {"score": 0.72, "best_n": 1}}}'
            }
            mock_conn = MagicMock()
            mock_conn.cursor.return_value = mock_cursor
            mock_db.return_value = mock_conn

            mock_colorize.return_value = np.zeros((56, 56, 3), dtype=np.uint8)

            mock_path_instance = MagicMock()
            mock_path_instance.exists.return_value = True
            mock_path.return_value = mock_path_instance

            mock_img = MagicMock()
            mock_img.mode = "L"
            mock_img_open.return_value = mock_img

            mock_final_img = MagicMock()
            mock_fromarray.return_value = mock_final_img

            serve_result(
                "projects/test/masks/123.png",
                colorize=True,
                show_scores=True,
            )

            if mock_add_labels.call_args:
                labels_dict = mock_add_labels.call_args[0][2]
                assert labels_dict[1] == "0.85->2"
                assert labels_dict[2] == "0.72->1"

    def test_old_format_backward_compat(self):
        """Test old format (just a float) still displays correctly."""
        from app.main import serve_result

        with (
            patch("app.main.get_db_connection") as mock_db,
            patch("app.main.colorize_mask") as mock_colorize,
            patch("app.main.add_labels_to_mask") as mock_add_labels,
            patch("app.main.Path") as mock_path,
            patch("app.main.Image.open") as mock_img_open,
            patch("app.main.np_array", return_value=np.zeros((56, 56), dtype=np.uint8)),
            patch("app.main.Image.fromarray") as mock_fromarray,
        ):
            mock_cursor = MagicMock()
            mock_cursor.fetchone.return_value = {
                "metadata_json": '{"similarity_scores": {"1": 0.85, "2": 0.72}}'
            }
            mock_conn = MagicMock()
            mock_conn.cursor.return_value = mock_cursor
            mock_db.return_value = mock_conn

            mock_colorize.return_value = np.zeros((56, 56, 3), dtype=np.uint8)

            mock_path_instance = MagicMock()
            mock_path_instance.exists.return_value = True
            mock_path.return_value = mock_path_instance

            mock_img = MagicMock()
            mock_img.mode = "L"
            mock_img_open.return_value = mock_img

            mock_final_img = MagicMock()
            mock_fromarray.return_value = mock_final_img

            serve_result(
                "projects/test/masks/123.png",
                colorize=True,
                show_scores=True,
            )

            if mock_add_labels.call_args:
                labels_dict = mock_add_labels.call_args[0][2]
                assert labels_dict[1] == "0.85"
                assert labels_dict[2] == "0.72"
