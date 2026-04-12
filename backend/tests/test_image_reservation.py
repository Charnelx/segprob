"""Tests for atomic image status reservation."""

import pytest
from unittest.mock import MagicMock, patch
from app.services.database import (
    reserve_image_for_processing,
    mark_stale_images_on_startup,
)


def _make_mock_image_row(**kwargs):
    defaults = {
        "id": "img-1",
        "project_id": "proj-1",
        "original_filename": "test.png",
        "stored_path": "/data/test.png",
        "status": "pending",
        "custom_settings_json": None,
        "error_message": None,
        "created_at": "2026-04-06T00:00:00",
        "updated_at": "2026-04-06T00:00:00",
        "project_settings_json": '{"sigma_color": 10}',
    }
    defaults.update(kwargs)
    return defaults


def _make_mock_cursor(row=None, rowcount=1):
    cursor = MagicMock()
    cursor.rowcount = rowcount
    if row is not None:
        cursor.fetchone.return_value = row
    return cursor


def _make_mock_conn(cursor):
    conn = MagicMock()
    conn.cursor.return_value = cursor
    return conn


class TestReserveImageForProcessing:
    """Test cases for reserve_image_for_processing function."""

    @patch("app.services.database.get_db_connection")
    def test_successful_reservation(self, mock_get_conn):
        cursor = _make_mock_cursor(row=_make_mock_image_row(), rowcount=1)
        conn = _make_mock_conn(cursor)
        mock_get_conn.return_value = conn

        success, data = reserve_image_for_processing("img-1")

        assert success is True
        assert data is not None
        assert data["id"] == "img-1"
        assert data["project_id"] == "proj-1"
        cursor.execute.assert_called()

    @patch("app.services.database.get_db_connection")
    def test_already_processing(self, mock_get_conn):
        cursor = _make_mock_cursor(row=None, rowcount=0)
        conn = _make_mock_conn(cursor)
        mock_get_conn.return_value = conn

        success, data = reserve_image_for_processing("img-1")

        assert success is False
        assert data is None

    @patch("app.services.database.get_db_connection")
    def test_image_not_found(self, mock_get_conn):
        cursor = _make_mock_cursor(row=None, rowcount=0)
        conn = _make_mock_conn(cursor)
        mock_get_conn.return_value = conn

        success, data = reserve_image_for_processing("nonexistent")

        assert success is False
        assert data is None

    @patch("app.services.database.get_db_connection")
    def test_atomic_update_query(self, mock_get_conn):
        cursor = _make_mock_cursor(row=_make_mock_image_row(), rowcount=1)
        conn = _make_mock_conn(cursor)
        mock_get_conn.return_value = conn

        reserve_image_for_processing("img-1")

        update_call = cursor.execute.call_args_list[0]
        query = update_call[0][0]
        assert "status = 'processing'" in query
        assert "status != 'processing'" in query


class TestMarkStaleImagesOnStartup:
    """Test cases for mark_stale_images_on_startup function."""

    @patch("app.services.database.get_db_connection")
    def test_marks_stale_images(self, mock_get_conn):
        cursor = MagicMock()
        cursor.rowcount = 3
        conn = _make_mock_conn(cursor)
        mock_get_conn.return_value = conn

        count = mark_stale_images_on_startup()

        assert count == 3
        cursor.execute.assert_called()
        update_call = cursor.execute.call_args[0]
        assert "status = 'failed'" in update_call[0]
        assert "status = 'processing'" in update_call[0]

    @patch("app.services.database.get_db_connection")
    def test_no_stale_images(self, mock_get_conn):
        cursor = MagicMock()
        cursor.rowcount = 0
        conn = _make_mock_conn(cursor)
        mock_get_conn.return_value = conn

        count = mark_stale_images_on_startup()

        assert count == 0
