"""Integration tests for async WebSocket handlers."""

import asyncio
import pytest
from unittest.mock import MagicMock, patch, AsyncMock
from fastapi.testclient import TestClient


class TestConcurrentRequests:
    """Test concurrent request handling."""

    @pytest.mark.asyncio
    async def test_concurrent_segmentation_different_images(self):
        """Test that segmenting different images concurrently works."""
        from app.api.websocket import handle_segmentation

        websocket1 = AsyncMock()
        websocket2 = AsyncMock()

        mock_row1 = {
            "id": "img-1",
            "project_id": "proj-1",
            "stored_path": "/data/test1.png",
            "project_settings_json": '{"sigma_color": 10}',
            "custom_settings_json": None,
        }

        mock_row2 = {
            "id": "img-2",
            "project_id": "proj-1",
            "stored_path": "/data/test2.png",
            "project_settings_json": '{"sigma_color": 10}',
            "custom_settings_json": None,
        }

        call_count = {"count": 0}

        async def mock_segment(*args, **kwargs):
            await asyncio.sleep(0.1)
            call_count["count"] += 1
            return (
                MagicMock(),
                MagicMock(),
                {"num_segments": 1, "eigengap_value": 0},
                {},
            )

        with patch("app.api.websocket.reserve_image_for_processing") as mock_reserve:
            mock_reserve.side_effect = [(True, mock_row1), (True, mock_row2)]

            with patch("app.api.websocket.SegmentationService") as MockService:
                mock_service = MagicMock()
                mock_service.segment_image = mock_segment
                mock_service.save_results.return_value = {"result_id": "result"}
                MockService.return_value = mock_service

                with patch("app.api.websocket.asyncio.to_thread") as mock_to_thread:

                    async def side_effect(func, *args, **kwargs):
                        return (
                            await func(*args, **kwargs)
                            if asyncio.iscoroutinefunction(func)
                            else func(*args, **kwargs)
                        )

                    mock_to_thread.side_effect = side_effect

                    results = await asyncio.gather(
                        handle_segmentation(websocket1, "img-1"),
                        handle_segmentation(websocket2, "img-2"),
                    )

        assert call_count["count"] == 2

    @pytest.mark.asyncio
    async def test_duplicate_processing_prevention(self):
        """Test that duplicate processing of same image is prevented."""
        from app.api.websocket import handle_segmentation

        websocket1 = AsyncMock()
        websocket2 = AsyncMock()

        mock_row = {
            "id": "img-1",
            "project_id": "proj-1",
            "stored_path": "/data/test.png",
            "project_settings_json": '{"sigma_color": 10}',
            "custom_settings_json": None,
        }

        with patch("app.api.websocket.reserve_image_for_processing") as mock_reserve:
            mock_reserve.side_effect = [(True, mock_row), (False, None)]

            with patch("app.api.websocket.SegmentationService") as MockService:
                mock_service = MagicMock()
                mock_service.segment_image.return_value = (
                    MagicMock(),
                    MagicMock(),
                    {"num_segments": 1},
                    {},
                )
                mock_service.save_results.return_value = {"result_id": "result"}
                MockService.return_value = mock_service

                with patch("app.api.websocket.asyncio.to_thread") as mock_to_thread:

                    async def side_effect(func, *args, **kwargs):
                        await asyncio.sleep(0.05)
                        return func(*args, **kwargs)

                    mock_to_thread.side_effect = side_effect

                    await asyncio.gather(
                        handle_segmentation(websocket1, "img-1"),
                        handle_segmentation(websocket2, "img-1"),
                    )

        error_call = websocket2.send_json.call_args[0][0]
        assert error_call["type"] == "error"
        assert "already being processed" in error_call["message"]


class TestErrorRecovery:
    """Test error state recovery."""

    @pytest.mark.asyncio
    async def test_segmentation_error_updates_status(self):
        """Test that segmentation errors properly update image status."""
        from app.api.websocket import handle_segmentation

        websocket = AsyncMock()

        mock_row = {
            "id": "img-1",
            "project_id": "proj-1",
            "stored_path": "/data/test.png",
            "project_settings_json": '{"sigma_color": 10}',
            "custom_settings_json": None,
        }

        with patch("app.api.websocket.reserve_image_for_processing") as mock_reserve:
            mock_reserve.return_value = (True, mock_row)

            with patch("app.api.websocket.SegmentationService") as MockService:
                mock_service = MagicMock()
                mock_service.segment_image.side_effect = RuntimeError("GPU OOM")
                mock_service.save_error = MagicMock()
                MockService.return_value = mock_service

                with patch("app.api.websocket.asyncio.to_thread") as mock_to_thread:

                    async def side_effect(func, *args, **kwargs):
                        return func(*args, **kwargs)

                    mock_to_thread.side_effect = side_effect

                    await handle_segmentation(websocket, "img-1")

        mock_service.save_error.assert_called_once_with("img-1", "GPU OOM")

        error_call = websocket.send_json.call_args_list[-1][0][0]
        assert error_call["type"] == "error"
        assert "GPU OOM" in error_call["error_message"]


class TestWebSocketStability:
    """Test WebSocket connection stability during long operations."""

    @pytest.mark.asyncio
    async def test_websocket_responsive_during_segmentation(self):
        """Test that WebSocket remains responsive during segmentation."""
        from app.api.websocket import handle_segmentation

        websocket = AsyncMock()

        mock_row = {
            "id": "img-1",
            "project_id": "proj-1",
            "stored_path": "/data/test.png",
            "project_settings_json": '{"sigma_color": 10}',
            "custom_settings_json": None,
        }

        events_received = []

        async def capture_event(msg):
            events_received.append(msg)

        websocket.send_json.side_effect = capture_event

        with patch("app.api.websocket.reserve_image_for_processing") as mock_reserve:
            mock_reserve.return_value = (True, mock_row)

            with patch("app.api.websocket.SegmentationService") as MockService:
                mock_service = MagicMock()
                mock_service.segment_image.return_value = (
                    MagicMock(),
                    MagicMock(),
                    {"num_segments": 1, "eigengap_value": 0},
                    {},
                )
                mock_service.save_results.return_value = {"result_id": "result"}
                MockService.return_value = mock_service

                with patch("app.api.websocket.asyncio.to_thread") as mock_to_thread:

                    async def side_effect(func, *args, **kwargs):
                        await asyncio.sleep(0.1)
                        return func(*args, **kwargs)

                    mock_to_thread.side_effect = side_effect

                    await handle_segmentation(websocket, "img-1")

        assert len(events_received) >= 2
        assert events_received[0]["type"] == "start"
        assert events_received[-1]["type"] == "complete"

    @pytest.mark.asyncio
    async def test_analysis_websocket_responsive(self):
        """Test that WebSocket remains responsive during analysis."""
        from app.api.websocket import handle_analysis

        websocket = AsyncMock()

        mock_row = MagicMock()
        mock_row.__getitem__ = lambda self, key: {
            "id": "img-1",
            "project_id": "proj-1",
            "stored_path": "/data/test.png",
            "project_settings_json": '{"sigma_color": 10}',
            "custom_settings_json": None,
        }[key]

        events_received = []

        async def capture_event(msg):
            events_received.append(msg)

        websocket.send_json.side_effect = capture_event

        with patch("app.api.websocket.get_db_connection") as mock_get_conn:
            cursor = MagicMock()
            cursor.fetchone.return_value = mock_row
            conn = MagicMock()
            conn.cursor.return_value = cursor
            mock_get_conn.return_value = conn

            with patch("app.api.websocket.AnalysisService") as MockService:
                mock_service = MagicMock()
                mock_service.analyze_image.return_value = (MagicMock(), MagicMock(), {})
                mock_service.save_analysis.return_value = {
                    "pca_path": "/data/pca.png",
                    "attention_path": "/data/attention.png",
                }
                MockService.return_value = mock_service

                with patch("app.api.websocket.asyncio.to_thread") as mock_to_thread:

                    async def side_effect(func, *args, **kwargs):
                        await asyncio.sleep(0.1)
                        return func(*args, **kwargs)

                    mock_to_thread.side_effect = side_effect

                    await handle_analysis(websocket, "img-1")

        assert len(events_received) >= 2
        assert events_received[0]["type"] == "analyze_start"
        assert events_received[-1]["type"] == "analyze_complete"
