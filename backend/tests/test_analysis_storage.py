import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch
import tempfile
import shutil


class TestAnalysisStorage:
    """Tests for analysis file storage and retrieval."""

    @pytest.fixture
    def temp_storage_dir(self):
        """Create a temporary directory for testing."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir, ignore_errors=True)

    def test_get_analyses_dir_returns_correct_path(self, temp_storage_dir):
        """Test that get_analyses_dir returns correct path."""
        from app.services.storage import StorageService

        with patch.object(StorageService, "get_project_dir") as mock_get_project:
            mock_get_project.return_value = Path(temp_storage_dir) / "test-project"
            result = StorageService.get_analyses_dir("test-project")

            assert "analyses" in str(result)

    def test_store_analysis_creates_directory(self, temp_storage_dir):
        """Test that store_analysis creates analyses directory."""
        from app.services.storage import StorageService

        project_id = "test-project"
        image_id = "test-image"

        with patch.object(StorageService, "get_analyses_dir") as mock_get_analyses_dir:
            analyses_dir = Path(temp_storage_dir) / "analyses"
            analyses_dir.mkdir(parents=True, exist_ok=True)
            mock_get_analyses_dir.return_value = analyses_dir

            with patch.object(StorageService, "create_project_dirs"):
                result = StorageService.store_analysis(
                    project_id, image_id, "pca", b"fake_png_data"
                )

            assert "analyses" in result
            assert "pca" in result

    def test_store_analysis_writes_png_file(self, temp_storage_dir):
        """Test that store_analysis writes PNG file to disk."""
        from app.services.storage import StorageService

        project_id = "test-project"
        image_id = "test-image"
        analyses_dir = Path(temp_storage_dir) / "analyses"
        analyses_dir.mkdir(parents=True, exist_ok=True)

        with patch.object(
            StorageService, "get_analyses_dir", return_value=analyses_dir
        ):
            with patch.object(StorageService, "create_project_dirs"):
                StorageService.store_analysis(
                    project_id, image_id, "pca", b"fake_png_data"
                )

        expected_file = analyses_dir / f"{image_id}_pca.png"
        assert expected_file.exists()
        assert expected_file.read_bytes() == b"fake_png_data"

    def test_store_analysis_returns_correct_url_format(self, temp_storage_dir):
        """Test that store_analysis returns correct URL format."""
        from app.services.storage import StorageService

        project_id = "test-project"
        image_id = "test-image"
        analyses_dir = Path(temp_storage_dir) / "analyses"
        analyses_dir.mkdir(parents=True, exist_ok=True)

        with patch.object(
            StorageService, "get_analyses_dir", return_value=analyses_dir
        ):
            with patch.object(StorageService, "create_project_dirs"):
                result = StorageService.store_analysis(
                    project_id, image_id, "attention", b"fake_png_data"
                )

        assert result.startswith("/api/v1/results/")
        assert project_id in result
        assert image_id in result
        assert "attention" in result

    def test_has_analysis_returns_true_when_files_exist(self, temp_storage_dir):
        """Test has_analysis returns True when both files exist."""
        from app.services.storage import StorageService

        project_id = "test-project"
        image_id = "test-image"
        analyses_dir = Path(temp_storage_dir) / "analyses"
        analyses_dir.mkdir(parents=True, exist_ok=True)

        (analyses_dir / f"{image_id}_pca.png").write_bytes(b"pca_data")
        (analyses_dir / f"{image_id}_attention.png").write_bytes(b"attention_data")

        with patch.object(
            StorageService, "get_analyses_dir", return_value=analyses_dir
        ):
            result = StorageService.has_analysis(project_id, image_id)

        assert result is True

    def test_has_analysis_returns_false_when_pca_missing(self, temp_storage_dir):
        """Test has_analysis returns False when PCA file missing."""
        from app.services.storage import StorageService

        project_id = "test-project"
        image_id = "test-image"
        analyses_dir = Path(temp_storage_dir) / "analyses"
        analyses_dir.mkdir(parents=True, exist_ok=True)

        (analyses_dir / f"{image_id}_attention.png").write_bytes(b"attention_data")

        with patch.object(
            StorageService, "get_analyses_dir", return_value=analyses_dir
        ):
            result = StorageService.has_analysis(project_id, image_id)

        assert result is False

    def test_has_analysis_returns_false_when_attention_missing(self, temp_storage_dir):
        """Test has_analysis returns False when attention file missing."""
        from app.services.storage import StorageService

        project_id = "test-project"
        image_id = "test-image"
        analyses_dir = Path(temp_storage_dir) / "analyses"
        analyses_dir.mkdir(parents=True, exist_ok=True)

        (analyses_dir / f"{image_id}_pca.png").write_bytes(b"pca_data")

        with patch.object(
            StorageService, "get_analyses_dir", return_value=analyses_dir
        ):
            result = StorageService.has_analysis(project_id, image_id)

        assert result is False

    def test_has_analysis_returns_false_when_dir_missing(self, temp_storage_dir):
        """Test has_analysis returns False when analyses dir missing."""
        from app.services.storage import StorageService

        project_id = "test-project"
        image_id = "test-image"
        analyses_dir = Path(temp_storage_dir) / "nonexistent"

        with patch.object(
            StorageService, "get_analyses_dir", return_value=analyses_dir
        ):
            result = StorageService.has_analysis(project_id, image_id)

        assert result is False

    def test_delete_image_files_removes_analysis_files(self, temp_storage_dir):
        """Test that delete_image_files removes analysis files."""
        from app.services.storage import StorageService

        project_id = "test-project"
        image_id = "test-image"

        analyses_dir = Path(temp_storage_dir) / "analyses"
        analyses_dir.mkdir(parents=True, exist_ok=True)
        (analyses_dir / f"{image_id}_pca.png").write_bytes(b"pca_data")
        (analyses_dir / f"{image_id}_attention.png").write_bytes(b"attention_data")

        with patch.object(
            StorageService, "get_analyses_dir", return_value=analyses_dir
        ):
            with patch.object(
                StorageService, "get_images_dir", return_value=Path(temp_storage_dir)
            ):
                with patch.object(
                    StorageService, "get_masks_dir", return_value=Path(temp_storage_dir)
                ):
                    with patch.object(
                        StorageService,
                        "get_boundaries_dir",
                        return_value=Path(temp_storage_dir),
                    ):
                        with patch.object(
                            StorageService,
                            "get_crops_dir",
                            return_value=Path(temp_storage_dir),
                        ):
                            StorageService.delete_image_files(project_id, image_id)

        assert not (analyses_dir / f"{image_id}_pca.png").exists()
        assert not (analyses_dir / f"{image_id}_attention.png").exists()


class TestAnalysisService:
    """Tests for AnalysisService class."""

    def test_analyze_image_returns_pca_and_attention(self):
        """Test that analyze_image returns both PCA and attention heatmaps."""
        from app.services.analysis import AnalysisService
        import numpy as np

        mock_config = MagicMock()
        mock_config.dino_max_dim = 56

        service = AnalysisService()

        mock_extractor = MagicMock()
        mock_extractor.extract_with_attention.return_value = (
            np.random.rand(4, 4, 768),
            np.random.rand(4, 4),
        )

        with patch.object(service, "get_extractor", return_value=mock_extractor):
            with patch("app.services.analysis.Image.open") as mock_open:
                mock_open.return_value = MagicMock()

                with patch(
                    "app.services.analysis.compute_pca_heatmap",
                    return_value=np.zeros((4, 4, 3), dtype=np.uint8),
                ):
                    with patch(
                        "app.services.analysis.compute_attention_heatmap",
                        return_value=np.zeros((4, 4, 3), dtype=np.uint8),
                    ):
                        pca, attention, metadata = service.analyze_image(
                            "fake_path", mock_config
                        )

        assert pca is not None
        assert attention is not None
        assert "patch_grid_h" in metadata

    def test_save_analysis_stores_both_files(self):
        """Test that save_analysis stores both PCA and attention files."""
        from app.services.analysis import AnalysisService
        import numpy as np

        service = AnalysisService()

        pca_heatmap = np.zeros((4, 4, 3), dtype=np.uint8)
        attention_heatmap = np.zeros((4, 4, 3), dtype=np.uint8)
        metadata = {"patch_grid_h": 4, "patch_grid_w": 4}

        with patch("app.services.analysis.StorageService.store_analysis") as mock_store:
            mock_store.side_effect = [
                "/api/v1/results/projects/test/analyses/img_pca.png",
                "/api/v1/results/projects/test/analyses/img_attention.png",
            ]

            result = service.save_analysis(
                "test-project",
                "test-image",
                pca_heatmap,
                attention_heatmap,
                metadata,
                1.5,
            )

        assert "pca_path" in result
        assert "attention_path" in result
        assert mock_store.call_count == 2
