import pytest
from unittest.mock import MagicMock, patch, AsyncMock
import numpy as np
from PIL import Image
import io


class TestAnalyzeWebSocket:
    """Integration tests for analyze WebSocket endpoint."""

    @pytest.fixture
    def mock_db_connection(self):
        """Create mock database connection."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor
        mock_conn.close = MagicMock()
        mock_conn.commit = MagicMock()
        return mock_conn, mock_cursor

    @pytest.fixture
    def sample_image_bytes(self):
        """Create sample image bytes for testing."""
        img = Image.fromarray(np.zeros((56, 56, 3), dtype=np.uint8))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    @pytest.mark.asyncio
    async def test_analyze_start_message_sent(self, mock_db_connection):
        """Test that analyze_start message is sent on analysis start."""
        from app.api.websocket import handle_analysis

        mock_conn, mock_cursor = mock_db_connection
        mock_cursor.fetchone.return_value = {
            "id": "test-image-id",
            "project_id": "test-project-id",
            "stored_path": "/data/test.png",
            "project_settings_json": '{"use_dino": true}',
            "custom_settings_json": None,
        }

        mock_websocket = AsyncMock()

        with patch("app.api.websocket.get_db_connection", return_value=mock_conn):
            with patch(
                "app.api.websocket.AnalysisService"
            ) as mock_analysis_service_class:
                mock_service = MagicMock()
                mock_service.analyze_image.return_value = (
                    np.zeros((4, 4, 3), dtype=np.uint8),
                    np.zeros((4, 4, 3), dtype=np.uint8),
                    {"patch_grid_h": 4, "patch_grid_w": 4},
                )
                mock_service.save_analysis.return_value = {
                    "pca_path": "/api/v1/results/projects/test/analyses/img_pca.png",
                    "attention_path": "/api/v1/results/projects/test/analyses/img_attention.png",
                }
                mock_analysis_service_class.return_value = mock_service

            with patch("app.api.websocket.SegmentationConfig") as mock_config:
                mock_config.__dataclass_fields__ = {"use_dino": MagicMock()}
                mock_config.return_value = MagicMock()

                await handle_analysis(mock_websocket, "test-image-id")

        calls = [c.args[0] for c in mock_websocket.send_json.call_args_list]
        assert any(c.get("type") == "analyze_start" for c in calls)

    @pytest.mark.asyncio
    async def test_analyze_complete_message_sent(self, mock_db_connection):
        """Test that analyze_complete message includes paths."""
        from app.api.websocket import handle_analysis

        mock_conn, mock_cursor = mock_db_connection
        mock_cursor.fetchone.return_value = {
            "id": "test-image-id",
            "project_id": "test-project-id",
            "stored_path": "/data/test.png",
            "project_settings_json": '{"use_dino": true}',
            "custom_settings_json": None,
        }

        mock_websocket = AsyncMock()

        with patch("app.api.websocket.get_db_connection", return_value=mock_conn):
            with patch(
                "app.api.websocket.AnalysisService"
            ) as mock_analysis_service_class:
                mock_service = MagicMock()
                mock_service.analyze_image.return_value = (
                    np.zeros((4, 4, 3), dtype=np.uint8),
                    np.zeros((4, 4, 3), dtype=np.uint8),
                    {"patch_grid_h": 4, "patch_grid_w": 4},
                )
                mock_service.save_analysis.return_value = {
                    "pca_path": "/api/v1/results/projects/test/analyses/img_pca.png",
                    "attention_path": "/api/v1/results/projects/test/analyses/img_attention.png",
                }
                mock_analysis_service_class.return_value = mock_service

                with patch("app.api.websocket.SegmentationConfig") as mock_config:
                    mock_config.__dataclass_fields__ = {"use_dino": MagicMock()}
                    mock_config.return_value = MagicMock()

                    await handle_analysis(mock_websocket, "test-image-id")

        calls = [c.args[0] for c in mock_websocket.send_json.call_args_list]
        complete_calls = [c for c in calls if c.get("type") == "analyze_complete"]
        assert len(complete_calls) == 1
        complete_msg = complete_calls[0]
        assert "pca_path" in complete_msg
        assert "attention_path" in complete_msg

    @pytest.mark.asyncio
    async def test_analyze_error_on_image_not_found(self):
        """Test that analyze_error is sent when image not found."""
        from app.api.websocket import handle_analysis

        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = None
        mock_conn.cursor.return_value = mock_cursor

        mock_websocket = AsyncMock()

        with patch("app.api.websocket.get_db_connection", return_value=mock_conn):
            await handle_analysis(mock_websocket, "nonexistent-image")

        calls = [c.args[0] for c in mock_websocket.send_json.call_args_list]
        error_calls = [c for c in calls if c.get("type") == "analyze_error"]
        assert len(error_calls) == 1

    @pytest.mark.asyncio
    async def test_analyze_error_on_exception(self, mock_db_connection):
        """Test that analyze_error is sent on analysis exception."""
        from app.api.websocket import handle_analysis

        mock_conn, mock_cursor = mock_db_connection
        mock_cursor.fetchone.return_value = {
            "id": "test-image-id",
            "project_id": "test-project-id",
            "stored_path": "/data/test.png",
            "project_settings_json": "{}",
            "custom_settings_json": None,
        }

        mock_websocket = AsyncMock()

        with patch("app.api.websocket.get_db_connection", return_value=mock_conn):
            with patch(
                "app.api.websocket.AnalysisService"
            ) as mock_analysis_service_class:
                mock_service = MagicMock()
                mock_service.analyze_image.side_effect = Exception("Analysis failed")
                mock_analysis_service_class.return_value = mock_service

                with patch("app.api.websocket.SegmentationConfig") as mock_config:
                    mock_config.__dataclass_fields__ = {}
                    mock_config.return_value = MagicMock()

                    await handle_analysis(mock_websocket, "test-image-id")

        calls = [c.args[0] for c in mock_websocket.send_json.call_args_list]
        error_calls = [c for c in calls if c.get("type") == "analyze_error"]
        assert len(error_calls) == 1
        assert "error_message" in error_calls[0]


class TestAnalyzeWebSocketRoute:
    """Tests for WebSocket route setup."""

    def test_analyze_route_exists(self):
        """Test that analyze WebSocket route is registered."""
        from app.api.websocket import router

        routes = [r.path for r in router.routes]
        assert any("analyze" in str(r) for r in routes)

    def test_analyze_route_path_format(self):
        """Test that analyze route has correct path format."""
        from app.api.websocket import router

        analyze_routes = [r for r in router.routes if "analyze" in str(r.path)]
        assert len(analyze_routes) > 0
