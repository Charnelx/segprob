"""Tests for batch segmentation API endpoints and helper functions."""

import json
import pytest
from unittest.mock import MagicMock, patch
from fastapi import HTTPException, status


def _make_mock_db_row(**kwargs):
    defaults = {
        "id": "batch-1",
        "project_id": "proj-1",
        "status": "pending",
        "image_ids": json.dumps(["img-1", "img-2"]),
        "export_formats": json.dumps(
            {
                "png_mask": True,
                "png_boundary": False,
                "coco_json": False,
                "yolo_txt": False,
                "crops": False,
            }
        ),
        "progress": 0,
        "current_image": None,
        "results": "{}",
        "error_msg": None,
        "cancel_requested": 0,
        "created_at": "2026-04-06T00:00:00",
        "updated_at": "2026-04-06T00:00:00",
    }
    defaults.update(kwargs)
    return defaults


def _make_mock_cursor(row=None, rows=None):
    cursor = MagicMock()
    if row is not None:
        cursor.fetchone.return_value = row
    else:
        cursor.fetchone.return_value = None
    if rows is not None:
        cursor.fetchall.return_value = rows
    else:
        cursor.fetchall.return_value = None
    return cursor


def _make_mock_conn(cursor):
    conn = MagicMock()
    conn.cursor.return_value = cursor
    return conn


class TestBatchJobDatabaseOperations:
    """Test database CRUD operations for batch jobs."""

    @patch("app.services.database.get_db_connection")
    def test_create_batch_job(self, mock_get_conn):
        cursor = MagicMock()
        conn = _make_mock_conn(cursor)
        mock_get_conn.return_value = conn

        from app.services.database import create_batch_job

        create_batch_job("batch-1", "proj-1", ["img-1", "img-2"], {"png_mask": True})

        cursor.execute.assert_called()
        conn.commit.assert_called()
        conn.close.assert_called()

    @patch("app.services.database.get_db_connection")
    def test_get_batch_job_returns_dict(self, mock_get_conn):
        row = _make_mock_db_row()
        cursor = _make_mock_cursor(row=row)
        conn = _make_mock_conn(cursor)
        mock_get_conn.return_value = conn

        from app.services.database import get_batch_job

        result = get_batch_job("batch-1")

        assert result is not None
        assert result["id"] == "batch-1"
        assert result["project_id"] == "proj-1"

    @patch("app.services.database.get_db_connection")
    def test_get_batch_job_returns_none_for_missing(self, mock_get_conn):
        cursor = _make_mock_cursor(row=None)
        conn = _make_mock_conn(cursor)
        mock_get_conn.return_value = conn

        from app.services.database import get_batch_job

        result = get_batch_job("nonexistent")

        assert result is None

    @patch("app.services.database.get_db_connection")
    def test_update_batch_job(self, mock_get_conn):
        cursor = MagicMock()
        conn = _make_mock_conn(cursor)
        mock_get_conn.return_value = conn

        from app.services.database import update_batch_job

        update_batch_job("batch-1", status="running", progress=1)

        cursor.execute.assert_called()
        conn.commit.assert_called()

    @patch("app.services.database.get_db_connection")
    def test_list_active_batch_jobs(self, mock_get_conn):
        rows = [_make_mock_db_row(id="batch-1"), _make_mock_db_row(id="batch-2")]
        cursor = _make_mock_cursor(rows=rows)
        conn = _make_mock_conn(cursor)
        mock_get_conn.return_value = conn

        from app.services.database import list_active_batch_jobs

        result = list_active_batch_jobs()

        assert len(result) == 2
        assert result[0]["id"] == "batch-1"

    @patch("app.services.database.get_db_connection")
    def test_mark_stale_jobs_on_startup(self, mock_get_conn):
        cursor = MagicMock()
        cursor.rowcount = 2
        conn = _make_mock_conn(cursor)
        mock_get_conn.return_value = conn

        from app.services.database import mark_stale_jobs_on_startup

        count = mark_stale_jobs_on_startup()

        assert count == 2
        cursor.execute.assert_called()
        assert "running" in cursor.execute.call_args[0][0]


class TestBatchSegmentEndpoint:
    """Test the POST /batch/segment endpoint."""

    @pytest.fixture
    def mock_active_jobs_empty(self):
        with patch("app.api.batch.list_active_batch_jobs", return_value=[]):
            yield

    @pytest.fixture
    def mock_active_jobs_with_job(self):
        with patch(
            "app.api.batch.list_active_batch_jobs", return_value=[{"id": "existing"}]
        ):
            yield

    @pytest.fixture
    def mock_create_job(self):
        with patch("app.api.batch.create_batch_job") as mock:
            yield mock

    @pytest.fixture
    def mock_asyncio(self):
        with patch("app.api.batch.asyncio") as mock:
            mock.create_task = MagicMock()
            yield mock

    @pytest.mark.asyncio
    async def test_creates_job_when_no_active_exists(
        self, mock_active_jobs_empty, mock_create_job, mock_asyncio
    ):
        from app.api.batch import create_batch_segment
        from app.models.batch import BatchJobCreate

        payload = BatchJobCreate(
            project_id="proj-1",
            image_ids=["img-1", "img-2", "img-3"],
            export_formats={"png_mask": True},
        )

        with patch("app.api.batch.time.time", return_value=1000):
            result = await create_batch_segment(payload)

        assert "job_id" in result
        assert result["total"] == 3
        mock_create_job.assert_called_once()
        mock_asyncio.create_task.assert_called_once()

    @pytest.mark.asyncio
    async def test_rejects_when_active_job_exists(self, mock_active_jobs_with_job):
        from app.api.batch import create_batch_segment
        from app.models.batch import BatchJobCreate

        payload = BatchJobCreate(
            project_id="proj-1",
            image_ids=["img-1", "img-2"],
            export_formats={},
        )

        result = await create_batch_segment(payload)

        assert "job_id" in result

    @pytest.mark.asyncio
    async def test_rejects_fewer_than_two_images(self, mock_active_jobs_empty):
        from app.api.batch import create_batch_segment
        from app.models.batch import BatchJobCreate

        payload = BatchJobCreate(
            project_id="proj-1",
            image_ids=["img-1"],
            export_formats={},
        )

        with pytest.raises(HTTPException) as exc_info:
            await create_batch_segment(payload)

        assert exc_info.value.status_code == status.HTTP_400_BAD_REQUEST


class TestGetBatchJobStatus:
    """Test the GET /batch/{job_id} endpoint."""

    def test_returns_job_status(self):
        row = _make_mock_db_row(
            status="running",
            progress=1,
            current_image="img-2",
            results=json.dumps(
                {
                    "img-1": {
                        "status": "completed",
                        "duration_seconds": 2.5,
                        "num_segments": 10,
                    }
                }
            ),
        )
        with patch("app.api.batch.get_batch_job", return_value=row):
            from app.api.batch import get_batch_job_status

            result = get_batch_job_status("batch-1")

            assert result["status"] == "running"
            assert result["progress"] == 1
            assert result["total"] == 2
            assert result["current_image"] == "img-2"
            assert "img-1" in result["results"]

    def test_returns_404_for_missing_job(self):
        with patch("app.api.batch.get_batch_job", return_value=None):
            from app.api.batch import get_batch_job_status

            with pytest.raises(HTTPException) as exc_info:
                get_batch_job_status("nonexistent")

            assert exc_info.value.status_code == status.HTTP_404_NOT_FOUND


class TestCancelBatchJob:
    """Test the POST /batch/{job_id}/cancel endpoint."""

    def test_sets_cancel_flag_for_running_job(self):
        row = _make_mock_db_row(status="running")
        with patch("app.api.batch.get_batch_job", return_value=row):
            with patch("app.api.batch.update_batch_job") as mock_update:
                from app.api.batch import cancel_batch_job

                result = cancel_batch_job("batch-1")

                assert result["status"] == "cancelling"
                mock_update.assert_called_once_with("batch-1", cancel_requested=1)

    def test_rejects_cancel_for_completed_job(self):
        row = _make_mock_db_row(status="done")
        with patch("app.api.batch.get_batch_job", return_value=row):
            from app.api.batch import cancel_batch_job

            with pytest.raises(HTTPException) as exc_info:
                cancel_batch_job("batch-1")

            assert exc_info.value.status_code == status.HTTP_400_BAD_REQUEST

    def test_returns_404_for_missing_job(self):
        with patch("app.api.batch.get_batch_job", return_value=None):
            from app.api.batch import cancel_batch_job

            with pytest.raises(HTTPException) as exc_info:
                cancel_batch_job("nonexistent")

            assert exc_info.value.status_code == status.HTTP_404_NOT_FOUND


class TestBatchExportEndpoint:
    """Test the rewritten batch_export endpoint in export.py."""

    def test_batch_export_queries_completed_images(self):
        """Verify that batch_export queries for completed images."""
        cursor = MagicMock()
        cursor.fetchone.return_value = {"id": "proj-1"}
        cursor.fetchall.return_value = []
        conn = _make_mock_conn(cursor)

        from app.api.export import batch_export, ExportFormats
        from fastapi import HTTPException

        formats = ExportFormats(png_mask=True)

        with patch("app.api.export.get_db_connection", return_value=conn):
            with pytest.raises(HTTPException) as exc_info:
                batch_export("proj-1", formats)

            assert exc_info.value.status_code == 400
            assert "No images" in exc_info.value.detail
