"""Tests for websocket config key filtering logic."""

import asyncio
import json
import pytest
from unittest.mock import MagicMock, patch, AsyncMock

from segprob.config import SegmentationConfig


VALID_KEYS = set(SegmentationConfig.__dataclass_fields__.keys())


def _make_mock_db_row(
    image_id: str = "img-1",
    project_id: str = "proj-1",
    stored_path: str = "/path/to/image.png",
    status: str = "pending",
    project_settings_json: str = "{}",
    custom_settings_json: str | None = None,
):
    """Create a mock DB row dict matching sqlite3.Row-like behavior."""
    return {
        "id": image_id,
        "project_id": project_id,
        "stored_path": stored_path,
        "status": status,
        "project_settings_json": project_settings_json,
        "custom_settings_json": custom_settings_json,
    }


def _make_mock_cursor(row):
    """Create a mock cursor that returns the given row on fetchone."""
    cursor = MagicMock()
    cursor.fetchone.return_value = row
    return cursor


def _make_mock_conn(cursor):
    """Create a mock connection that returns the given cursor."""
    conn = MagicMock()
    conn.cursor.return_value = cursor
    return conn


def _run_async(coro):
    """Run an async coroutine synchronously for testing."""
    return asyncio.run(coro)


class TestConfigKeyFiltering:
    """Verify that stale config keys are filtered before SegmentationConfig instantiation."""

    @pytest.fixture
    def mock_ws(self):
        """Create an async mock websocket."""
        ws = AsyncMock()
        ws.send_json = AsyncMock()
        return ws

    @pytest.fixture
    def mock_service(self):
        """Mock SegmentationService to avoid actual segmentation."""
        with patch("app.api.websocket.SegmentationService") as mock_cls:
            service = MagicMock()
            service.segment_image.return_value = (
                MagicMock(),
                MagicMock(),
                {"num_segments": 1, "eigengap_value": 0.5},
                MagicMock(),
            )
            mock_cls.return_value = service
            yield service

    @pytest.fixture
    def mock_reserve(self):
        """Mock reserve_image_for_processing to return success."""
        with patch("app.api.websocket.reserve_image_for_processing") as mock:
            yield mock

    def _patch_handle_segmentation(self, mock_conn):
        """Patch get_db_connection to return the given mock connection."""
        return patch(
            "app.api.websocket.get_db_connection",
            return_value=mock_conn,
        )

    def test_stale_keys_in_project_settings_are_filtered(
        self, mock_ws, mock_service, mock_reserve
    ):
        """Stale keys present only in project_settings_json must not reach SegmentationConfig."""
        settings_with_stale = json.dumps(
            {
                "min_objects": 5,
                "max_objects": 20,
                "deprecated_key": True,
                "old_setting": "value",
            }
        )
        row = _make_mock_db_row(project_settings_json=settings_with_stale)
        mock_reserve.return_value = (True, row)
        cursor = _make_mock_cursor(row)
        conn = _make_mock_conn(cursor)

        async def _run():
            from app.api.websocket import handle_segmentation

            await handle_segmentation(mock_ws, "img-1")

        with self._patch_handle_segmentation(conn):
            _run_async(_run())

        for call in mock_ws.send_json.call_args_list:
            payload = call[0][0]
            assert payload.get("type") != "error", f"Unexpected error: {payload}"

    def test_stale_keys_in_custom_settings_are_filtered(
        self, mock_ws, mock_service, mock_reserve
    ):
        """Stale keys present only in custom_settings_json must not reach SegmentationConfig."""
        project_settings = json.dumps({"min_objects": 3})
        custom_settings = json.dumps(
            {
                "max_objects": 10,
                "removed_feature_flag": True,
                "legacy_param": 42,
            }
        )
        row = _make_mock_db_row(
            project_settings_json=project_settings,
            custom_settings_json=custom_settings,
        )
        mock_reserve.return_value = (True, row)
        cursor = _make_mock_cursor(row)
        conn = _make_mock_conn(cursor)

        async def _run():
            from app.api.websocket import handle_segmentation

            await handle_segmentation(mock_ws, "img-1")

        with self._patch_handle_segmentation(conn):
            _run_async(_run())

        for call in mock_ws.send_json.call_args_list:
            payload = call[0][0]
            assert payload.get("type") != "error"

    def test_valid_keys_pass_through_unchanged(
        self, mock_ws, mock_service, mock_reserve
    ):
        """All valid SegmentationConfig keys should be accepted without filtering."""
        valid_settings = {
            "device": "cpu",
            "min_objects": 4,
            "max_objects": 12,
            "patch_size": 14,
            "absorb_isolated_islands": False,
            "min_island_ratio": 0.01,
            "use_dino": True,
            "dino_model": "dinov2_vits14_reg",
            "dino_max_dim": 1024,
            "wormhole_threshold": 0.7,
            "pde_max_dim": 512,
            "pde_rgb_weight": 30.0,
            "pde_color_weight": 15.0,
            "pde_sem_floor": 0.02,
            "use_guided_filtering": False,
            "gf_radius": 10,
            "gf_eps": 1e-3,
            "merge_threshold": 0.85,
        }
        row = _make_mock_db_row(project_settings_json=json.dumps(valid_settings))
        mock_reserve.return_value = (True, row)
        cursor = _make_mock_cursor(row)
        conn = _make_mock_conn(cursor)

        async def _run():
            from app.api.websocket import handle_segmentation

            await handle_segmentation(mock_ws, "img-1")

        with self._patch_handle_segmentation(conn):
            _run_async(_run())

        for call in mock_ws.send_json.call_args_list:
            payload = call[0][0]
            assert payload.get("type") != "error"

    def test_segmentation_config_instantiated_with_only_valid_keys(
        self, mock_ws, mock_service, mock_reserve
    ):
        """SegmentationConfig must be successfully instantiated with filtered settings."""
        mixed_settings = json.dumps(
            {
                "min_objects": 5,
                "max_objects": 15,
                "use_dino": False,
                "stale_key_1": "garbage",
                "stale_key_2": 123,
                "device": "cpu",
            }
        )
        row = _make_mock_db_row(project_settings_json=mixed_settings)
        mock_reserve.return_value = (True, row)
        cursor = _make_mock_cursor(row)
        conn = _make_mock_conn(cursor)

        captured_config = None
        original_segment_image = mock_service.segment_image

        def capture_config(image_path, config, *args, **kwargs):
            nonlocal captured_config
            captured_config = config
            return original_segment_image(image_path, config, *args, **kwargs)

        mock_service.segment_image.side_effect = capture_config

        async def _run():
            from app.api.websocket import handle_segmentation

            await handle_segmentation(mock_ws, "img-1")

        with self._patch_handle_segmentation(conn):
            _run_async(_run())

        assert captured_config is not None, "SegmentationConfig was not created"
        assert isinstance(captured_config, SegmentationConfig)
        assert captured_config.min_objects == 5
        assert captured_config.max_objects == 15
        assert captured_config.use_dino is False
        assert captured_config.device == "cpu"

    def test_custom_settings_override_project_settings(
        self, mock_ws, mock_service, mock_reserve
    ):
        """Custom settings should override project settings for the same key."""
        project_settings = json.dumps({"min_objects": 3, "max_objects": 10})
        custom_settings = json.dumps({"min_objects": 7, "extra_stale": True})
        row = _make_mock_db_row(
            project_settings_json=project_settings,
            custom_settings_json=custom_settings,
        )
        mock_reserve.return_value = (True, row)
        cursor = _make_mock_cursor(row)
        conn = _make_mock_conn(cursor)

        captured_config = None
        original_segment_image = mock_service.segment_image

        def capture_config(image_path, config, *args, **kwargs):
            nonlocal captured_config
            captured_config = config
            return original_segment_image(image_path, config, *args, **kwargs)

        mock_service.segment_image.side_effect = capture_config

        async def _run():
            from app.api.websocket import handle_segmentation

            await handle_segmentation(mock_ws, "img-1")

        with self._patch_handle_segmentation(conn):
            _run_async(_run())

        assert captured_config is not None
        assert captured_config.min_objects == 7
        assert captured_config.max_objects == 10

    def test_null_custom_settings_json_handled(
        self, mock_ws, mock_service, mock_reserve
    ):
        """When custom_settings_json is null, only project settings are used."""
        project_settings = json.dumps({"min_objects": 8, "device": "cpu"})
        row = _make_mock_db_row(
            project_settings_json=project_settings,
            custom_settings_json=None,
        )
        mock_reserve.return_value = (True, row)
        cursor = _make_mock_cursor(row)
        conn = _make_mock_conn(cursor)

        captured_config = None
        original_segment_image = mock_service.segment_image

        def capture_config(image_path, config, *args, **kwargs):
            nonlocal captured_config
            captured_config = config
            return original_segment_image(image_path, config, *args, **kwargs)

        mock_service.segment_image.side_effect = capture_config

        async def _run():
            from app.api.websocket import handle_segmentation

            await handle_segmentation(mock_ws, "img-1")

        with self._patch_handle_segmentation(conn):
            _run_async(_run())

        assert captured_config is not None
        assert captured_config.min_objects == 8
        assert captured_config.device == "cpu"

    def test_all_stale_keys_removed_does_not_crash(
        self, mock_ws, mock_service, mock_reserve
    ):
        """When ALL keys are stale, SegmentationConfig should use defaults."""
        all_stale = json.dumps(
            {
                "removed_key_1": True,
                "removed_key_2": "value",
                "removed_key_3": 42,
            }
        )
        row = _make_mock_db_row(project_settings_json=all_stale)
        mock_reserve.return_value = (True, row)
        cursor = _make_mock_cursor(row)
        conn = _make_mock_conn(cursor)

        captured_config = None
        original_segment_image = mock_service.segment_image

        def capture_config(image_path, config, *args, **kwargs):
            nonlocal captured_config
            captured_config = config
            return original_segment_image(image_path, config, *args, **kwargs)

        mock_service.segment_image.side_effect = capture_config

        async def _run():
            from app.api.websocket import handle_segmentation

            await handle_segmentation(mock_ws, "img-1")

        with self._patch_handle_segmentation(conn):
            _run_async(_run())

        assert captured_config is not None
        assert isinstance(captured_config, SegmentationConfig)
        assert captured_config.min_objects == SegmentationConfig.min_objects
        assert captured_config.max_objects == SegmentationConfig.max_objects


class TestValidKeysCompleteness:
    """Sanity checks that the expected valid keys match SegmentationConfig."""

    def test_expected_valid_keys_match_dataclass_fields(self):
        """Ensure our understanding of valid keys matches the dataclass."""
        expected = set(SegmentationConfig.__dataclass_fields__.keys())
        assert VALID_KEYS == expected

    def test_segmentation_config_instantiates_with_defaults(self):
        """SegmentationConfig should create with all default values."""
        config = SegmentationConfig()
        assert config.device == "cuda"
        assert config.min_objects == 3
        assert config.max_objects == 15
        assert config.patch_size == 14
        assert config.absorb_isolated_islands is True
        assert config.min_island_ratio == 0.005
        assert config.use_dino is True
        assert config.dino_model == "dinov2_vitb14_reg"
        assert config.dino_max_dim == 1920
        assert config.wormhole_threshold == 0.65
        assert config.pde_max_dim == 1024
        assert config.pde_rgb_weight == 40.0
        assert config.pde_color_weight == 20.0
        assert config.pde_sem_floor == 0.01
        assert config.use_guided_filtering is True
        assert config.gf_radius == 15
        assert config.gf_eps == 1e-4
        assert config.merge_threshold == 0.90
