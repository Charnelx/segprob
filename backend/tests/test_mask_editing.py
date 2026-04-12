"""Tests for mask editing API endpoints."""

import io
from unittest.mock import MagicMock, patch
from PIL import Image

from fastapi.testclient import TestClient
from app.main import app


def _create_test_mask_png(width=64, height=64, num_segments=3):
    """Create a simple test mask PNG with numbered segments."""
    import numpy as np

    mask = np.zeros((height, width), dtype=np.uint8)
    seg_width = width // (num_segments + 1)
    for i in range(1, num_segments + 1):
        mask[:, (i - 1) * seg_width : i * seg_width] = i
    img = Image.fromarray(mask)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf.getvalue()


def _mock_db_conn(image_id="img-1", project_id="proj-1"):
    """Create a mock DB connection that returns the given image/project."""
    image_row = {"id": image_id, "project_id": project_id}
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_cursor.fetchone.return_value = image_row
    mock_conn.cursor.return_value = mock_cursor
    mock_conn.__enter__ = MagicMock(return_value=mock_conn)
    mock_conn.__exit__ = MagicMock(return_value=False)
    return mock_conn, mock_cursor


class TestGetMaskRaw:
    """Tests for GET /api/v1/images/{id}/mask-raw endpoint."""

    def test_get_mask_raw_existing_mask(self, tmp_path):
        """GET /mask-raw returns 200 with PNG content for existing mask."""
        mask_data = _create_test_mask_png()
        project_id = "proj-1"
        image_id = "img-1"

        masks_dir = tmp_path / "projects" / project_id / "masks"
        masks_dir.mkdir(parents=True)
        (masks_dir / f"{image_id}.png").write_bytes(mask_data)

        mock_conn, mock_cursor = _mock_db_conn(image_id, project_id)

        with (
            patch("app.api.images.get_db_connection", return_value=mock_conn),
            patch(
                "app.api.images.StorageService.get_masks_dir", return_value=masks_dir
            ),
        ):
            client = TestClient(app)
            response = client.get(f"/api/v1/images/{image_id}/mask-raw")

        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"
        assert response.content == mask_data

    def test_get_mask_raw_no_mask(self, tmp_path):
        """GET /mask-raw returns 404 when mask file doesn't exist."""
        project_id = "proj-1"
        image_id = "img-1"

        masks_dir = tmp_path / "projects" / project_id / "masks"
        masks_dir.mkdir(parents=True)

        mock_conn, mock_cursor = _mock_db_conn(image_id, project_id)

        with (
            patch("app.api.images.get_db_connection", return_value=mock_conn),
            patch(
                "app.api.images.StorageService.get_masks_dir", return_value=masks_dir
            ),
        ):
            client = TestClient(app)
            response = client.get(f"/api/v1/images/{image_id}/mask-raw")

        assert response.status_code == 404

    def test_get_mask_raw_invalid_image(self):
        """GET /mask-raw returns 404 for non-existent image."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = None
        mock_conn.cursor.return_value = mock_cursor

        with patch("app.api.images.get_db_connection", return_value=mock_conn):
            client = TestClient(app)
            response = client.get("/api/v1/images/nonexistent/mask-raw")

        assert response.status_code == 404


class TestSaveMask:
    """Tests for POST /api/v1/images/{id}/mask endpoint."""

    def test_save_mask_success(self, tmp_path):
        """POST /mask with PNG returns 204 and overwrites file."""
        project_id = "proj-1"
        image_id = "img-1"

        masks_dir = tmp_path / "projects" / project_id / "masks"
        masks_dir.mkdir(parents=True)
        original_mask = _create_test_mask_png(num_segments=2)
        (masks_dir / f"{image_id}.png").write_bytes(original_mask)

        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = {"id": image_id, "project_id": project_id}
        mock_conn.cursor.return_value = mock_cursor

        new_mask = _create_test_mask_png(num_segments=5)

        with (
            patch("app.api.images.get_db_connection", return_value=mock_conn),
            patch(
                "app.api.images.StorageService.get_masks_dir", return_value=masks_dir
            ),
            patch("app.api.images.get_timestamp", return_value="2026-01-01T00:00:00Z"),
        ):
            client = TestClient(app)
            response = client.post(
                f"/api/v1/images/{image_id}/mask",
                files={"file": ("mask.png", new_mask, "image/png")},
            )

        assert response.status_code == 204
        saved_data = (masks_dir / f"{image_id}.png").read_bytes()
        assert saved_data == new_mask
        mock_cursor.execute.assert_called()

    def test_save_mask_invalid_content_type(self, tmp_path):
        """POST /mask with non-PNG returns 400."""
        project_id = "proj-1"
        image_id = "img-1"

        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = {"id": image_id, "project_id": project_id}
        mock_conn.cursor.return_value = mock_cursor

        with (
            patch("app.api.images.get_db_connection", return_value=mock_conn),
        ):
            client = TestClient(app)
            response = client.post(
                f"/api/v1/images/{image_id}/mask",
                files={"file": ("mask.jpg", b"fake jpeg data", "image/jpeg")},
            )

        assert response.status_code == 400

    def test_save_mask_invalid_image(self):
        """POST /mask for non-existent image returns 404."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = None
        mock_conn.cursor.return_value = mock_cursor

        with patch("app.api.images.get_db_connection", return_value=mock_conn):
            client = TestClient(app)
            response = client.post(
                "/api/v1/images/nonexistent/mask",
                files={"file": ("mask.png", b"fake png", "image/png")},
            )

        assert response.status_code == 404

    def test_save_mask_preserves_format(self, tmp_path):
        """Saved file is valid PNG with correct dimensions."""
        project_id = "proj-1"
        image_id = "img-1"
        width, height = 128, 64

        masks_dir = tmp_path / "projects" / project_id / "masks"
        masks_dir.mkdir(parents=True)

        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = {"id": image_id, "project_id": project_id}
        mock_conn.cursor.return_value = mock_cursor

        mask_data = _create_test_mask_png(width=width, height=height)

        with (
            patch("app.api.images.get_db_connection", return_value=mock_conn),
            patch(
                "app.api.images.StorageService.get_masks_dir", return_value=masks_dir
            ),
            patch("app.api.images.get_timestamp", return_value="2026-01-01T00:00:00Z"),
        ):
            client = TestClient(app)
            response = client.post(
                f"/api/v1/images/{image_id}/mask",
                files={"file": ("mask.png", mask_data, "image/png")},
            )

        assert response.status_code == 204
        saved_path = masks_dir / f"{image_id}.png"
        assert saved_path.exists()
        img = Image.open(saved_path)
        assert img.size == (width, height)
        assert img.mode == "L"

    def test_save_mask_updates_timestamp(self, tmp_path):
        """Image updated_at changes after save."""
        project_id = "proj-1"
        image_id = "img-1"

        masks_dir = tmp_path / "projects" / project_id / "masks"
        masks_dir.mkdir(parents=True)
        (masks_dir / f"{image_id}.png").write_bytes(_create_test_mask_png())

        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = {"id": image_id, "project_id": project_id}
        mock_conn.cursor.return_value = mock_cursor

        mask_data = _create_test_mask_png()

        with (
            patch("app.api.images.get_db_connection", return_value=mock_conn),
            patch(
                "app.api.images.StorageService.get_masks_dir", return_value=masks_dir
            ),
            patch("app.api.images.get_timestamp", return_value="2026-01-01T00:00:00Z"),
        ):
            client = TestClient(app)
            client.post(
                f"/api/v1/images/{image_id}/mask",
                files={"file": ("mask.png", mask_data, "image/png")},
            )

        calls = [str(call) for call in mock_cursor.execute.call_args_list]
        assert any("UPDATE images SET updated_at" in c for c in calls)
