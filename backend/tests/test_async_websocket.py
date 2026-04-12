"""Tests for async WebSocket handlers."""

import asyncio
import json
import pytest
from unittest.mock import MagicMock, patch, AsyncMock
from app.api.websocket import handle_segmentation, handle_analysis


class TestHandleSegmentation:
    """Test cases for handle_segmentation async handler."""

    @pytest.mark.asyncio
    async def test_already_processing_returns_error(self):
        websocket = AsyncMock()

        with patch("app.api.websocket.reserve_image_for_processing") as mock_reserve:
            mock_reserve.return_value = (False, None)

            await handle_segmentation(websocket, "img-1")

            websocket.send_json.assert_called_once()
            call_args = websocket.send_json.call_args[0][0]
            assert call_args["type"] == "error"
            assert "already being processed" in call_args["message"]

    @pytest.mark.asyncio
    async def test_image_not_found_returns_error(self):
        websocket = AsyncMock()

        with patch("app.api.websocket.reserve_image_for_processing") as mock_reserve:
            mock_reserve.return_value = (True, None)

            await handle_segmentation(websocket, "nonexistent")

            websocket.send_json.assert_called_once()
            call_args = websocket.send_json.call_args[0][0]
            assert call_args["type"] == "error"
            assert "not found" in call_args["message"]

    @pytest.mark.asyncio
    async def test_sends_start_message_on_success(self):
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
                mock_service.segment_image.return_value = (
                    MagicMock(),  # label_map
                    MagicMock(),  # boundaries
                    {"num_segments": 5, "eigengap_value": 0.5},  # metadata
                    {},  # similarity_scores
                )
                mock_service.save_results.return_value = {"result_id": "img-1_result"}
                MockService.return_value = mock_service

                with patch(
                    "app.api.websocket.asyncio.to_thread", new_callable=AsyncMock
                ) as mock_to_thread:

                    async def side_effect(func, *args):
                        return func(*args)

                    mock_to_thread.side_effect = side_effect

                    await handle_segmentation(websocket, "img-1")

        start_call = websocket.send_json.call_args_list[0][0][0]
        assert start_call["type"] == "start"
        assert start_call["image_id"] == "img-1"

    @pytest.mark.asyncio
    async def test_sends_complete_on_success(self):
        websocket = AsyncMock()

        mock_row = {
            "id": "img-1",
            "project_id": "proj-1",
            "stored_path": "/data/test.png",
            "project_settings_json": '{"min_objects": 3}',
            "custom_settings_json": None,
        }

        with patch("app.api.websocket.reserve_image_for_processing") as mock_reserve:
            mock_reserve.return_value = (True, mock_row)

            with patch("app.api.websocket.SegmentationService") as MockService:
                mock_service = MagicMock()
                mock_service.segment_image.return_value = (
                    MagicMock(),
                    MagicMock(),
                    {"num_segments": 5, "eigengap_value": 0.5},
                    {},
                )
                mock_service.save_results.return_value = {"result_id": "img-1_result"}
                mock_service.extract_crops.return_value = None
                mock_service.save_error.return_value = None
                MockService.return_value = mock_service

                with patch(
                    "app.api.websocket.asyncio.to_thread", new_callable=AsyncMock
                ) as mock_to_thread:
                    call_count = 0

                    async def side_effect(func, *args, **kwargs):
                        nonlocal call_count
                        call_count += 1
                        if call_count == 1:
                            return mock_service.segment_image.return_value
                        elif call_count == 2:
                            return mock_service.save_results.return_value
                        return None

                    mock_to_thread.side_effect = side_effect

                    await handle_segmentation(websocket, "img-1")

                    complete_call = websocket.send_json.call_args_list[-1][0][0]
                    assert complete_call["type"] == "complete"
                    assert complete_call["image_id"] == "img-1"

    @pytest.mark.asyncio
    async def test_sends_error_on_exception(self):
        websocket = AsyncMock()

        mock_row = {
            "id": "img-1",
            "project_id": "proj-1",
            "stored_path": "/data/test.png",
            "project_settings_json": '{"min_objects": 3}',
            "custom_settings_json": None,
        }

        with patch("app.api.websocket.reserve_image_for_processing") as mock_reserve:
            mock_reserve.return_value = (True, mock_row)

            with patch("app.api.websocket.SegmentationService") as MockService:
                mock_service = MagicMock()
                mock_service.segment_image.side_effect = RuntimeError(
                    "Segmentation failed"
                )
                mock_service.save_error.return_value = None
                MockService.return_value = mock_service

                with patch(
                    "app.api.websocket.asyncio.to_thread", new_callable=AsyncMock
                ) as mock_to_thread:

                    async def side_effect(func, *args):
                        return func(*args)

                    mock_to_thread.side_effect = side_effect

                    await handle_segmentation(websocket, "img-1")

        error_call = websocket.send_json.call_args_list[-1][0][0]
        assert error_call["type"] == "error"
        assert "Segmentation failed" in error_call["error_message"]


class TestHandleAnalysis:
    """Test cases for handle_analysis async handler."""

    @pytest.mark.asyncio
    async def test_image_not_found_returns_error(self):
        websocket = AsyncMock()

        with patch("app.api.websocket.get_db_connection") as mock_get_conn:
            cursor = MagicMock()
            cursor.fetchone.return_value = None
            conn = MagicMock()
            conn.cursor.return_value = cursor
            mock_get_conn.return_value = conn

            await handle_analysis(websocket, "nonexistent")

            websocket.send_json.assert_called_once()
            call_args = websocket.send_json.call_args[0][0]
            assert call_args["type"] == "analyze_error"
            assert "not found" in call_args["error_message"]

    @pytest.mark.asyncio
    async def test_sends_analyze_start(self):
        websocket = AsyncMock()

        mock_row = MagicMock()
        mock_row.__getitem__ = lambda self, key: {
            "id": "img-1",
            "project_id": "proj-1",
            "stored_path": "/data/test.png",
            "project_settings_json": '{"sigma_color": 10}',
            "custom_settings_json": None,
        }[key]
        mock_row.__contains__ = lambda self, key: (
            key
            in [
                "stored_path",
                "project_settings_json",
                "custom_settings_json",
                "project_id",
            ]
        )

        with patch("app.api.websocket.get_db_connection") as mock_get_conn:
            cursor = MagicMock()
            cursor.fetchone.return_value = mock_row
            conn = MagicMock()
            conn.cursor.return_value = cursor
            mock_get_conn.return_value = conn

            with patch("app.api.websocket.AnalysisService") as MockService:
                mock_service = MagicMock()
                mock_service.analyze_image.return_value = (
                    MagicMock(),  # pca_heatmap
                    MagicMock(),  # attention_heatmap
                    {},  # metadata
                )
                mock_service.save_analysis.return_value = {
                    "pca_path": "/data/pca.png",
                    "attention_path": "/data/attention.png",
                }
                MockService.return_value = mock_service

                with patch(
                    "app.api.websocket.asyncio.to_thread", new_callable=AsyncMock
                ) as mock_to_thread:

                    async def side_effect(func, *args):
                        return func(*args)

                    mock_to_thread.side_effect = side_effect

                    await handle_analysis(websocket, "img-1")

        start_call = websocket.send_json.call_args_list[0][0][0]
        assert start_call["type"] == "analyze_start"
