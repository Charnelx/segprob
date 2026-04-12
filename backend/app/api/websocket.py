import asyncio
import json
import time
from typing import Dict, Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from segprob.config import SegmentationConfig

from ..services.database import get_db_connection, reserve_image_for_processing
from ..services.segmenter import SegmentationService, logger
from ..services.analysis import AnalysisService

router = APIRouter(prefix="/api/v1/ws", tags=["websocket"])


class SegmentRequest(BaseModel):
    settings: Dict[str, Any] = {}


async def handle_segmentation(websocket: WebSocket, image_id: str):
    success, row = reserve_image_for_processing(image_id)

    if not success:
        await websocket.send_json(
            {"type": "error", "message": "Image is already being processed"}
        )
        return

    if not row:
        await websocket.send_json({"type": "error", "message": "Image not found"})
        return

    image_path = row["stored_path"]
    project_settings = json.loads(row["project_settings_json"])
    custom_settings = (
        json.loads(row["custom_settings_json"]) if row["custom_settings_json"] else {}
    )

    effective_settings = {**project_settings, **custom_settings}

    allowed_keys = SegmentationConfig.__dataclass_fields__.keys()
    filtered_settings = {
        k: v for k, v in effective_settings.items() if k in allowed_keys
    }

    config = SegmentationConfig(**filtered_settings)

    service = SegmentationService()

    await websocket.send_json({"type": "start", "image_id": image_id})

    start_time = time.time()
    try:
        label_map, boundaries, metadata, similarity_scores = await asyncio.to_thread(
            service.segment_image, image_path, config
        )

        duration = time.time() - start_time

        await asyncio.to_thread(
            service.save_results,
            project_id=row["project_id"],
            image_id=image_id,
            mask=label_map,
            boundaries=boundaries,
            metadata=metadata,
            similarity_scores=similarity_scores,
            duration_seconds=duration,
        )

        if metadata.get("num_segments", 0) > 0:
            await asyncio.to_thread(
                service.extract_crops,
                image_path,
                row["project_id"],
                image_id,
                label_map,
                metadata["num_segments"],
            )

        await websocket.send_json(
            {
                "type": "complete",
                "image_id": image_id,
                "duration_seconds": round(duration, 2),
                "num_segments": metadata.get("num_segments", 0),
                "eigengap_value": metadata.get("eigengap_value", 0),
            }
        )

    except Exception as e:
        duration = time.time() - start_time
        await asyncio.to_thread(service.save_error, image_id, str(e))

        await websocket.send_json(
            {
                "type": "error",
                "image_id": image_id,
                "error_message": str(e),
            }
        )


async def handle_analysis(websocket: WebSocket, image_id: str):
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT i.*, p.settings_json as project_settings_json
        FROM images i
        JOIN projects p ON i.project_id = p.id
        WHERE i.id = ?
        """,
        (image_id,),
    )
    row = cursor.fetchone()
    conn.close()

    if not row:
        await websocket.send_json(
            {
                "type": "analyze_error",
                "image_id": image_id,
                "error_message": "Image not found",
            }
        )
        return

    image_path = row["stored_path"]
    project_settings = json.loads(row["project_settings_json"])
    custom_settings = (
        json.loads(row["custom_settings_json"]) if row["custom_settings_json"] else {}
    )

    effective_settings = {**project_settings, **custom_settings}

    allowed_keys = SegmentationConfig.__dataclass_fields__.keys()
    filtered_settings = {
        k: v for k, v in effective_settings.items() if k in allowed_keys
    }

    config = SegmentationConfig(**filtered_settings)

    service = AnalysisService()

    await websocket.send_json({"type": "analyze_start", "image_id": image_id})

    start_time = time.time()
    try:
        pca_heatmap, attention_heatmap, metadata = await asyncio.to_thread(
            service.analyze_image, image_path, config
        )

        duration = time.time() - start_time

        paths = await asyncio.to_thread(
            service.save_analysis,
            project_id=row["project_id"],
            image_id=image_id,
            pca_heatmap=pca_heatmap,
            attention_heatmap=attention_heatmap,
            metadata=metadata,
            duration_seconds=duration,
        )

        await websocket.send_json(
            {
                "type": "analyze_complete",
                "image_id": image_id,
                "pca_path": paths["pca_path"],
                "attention_path": paths["attention_path"],
                "duration_seconds": round(duration, 2),
            }
        )

    except Exception as e:
        await websocket.send_json(
            {
                "type": "analyze_error",
                "image_id": image_id,
                "error_message": str(e),
            }
        )


@router.websocket("/segment/{image_id}")
async def websocket_segment(websocket: WebSocket, image_id: str):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            request = json.loads(data)
            if request.get("action") == "segment":
                await handle_segmentation(websocket, image_id)
    except WebSocketDisconnect:
        pass


@router.websocket("/analyze/{image_id}")
async def websocket_analyze(websocket: WebSocket, image_id: str):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            request = json.loads(data)
            if request.get("action") == "analyze":
                await handle_analysis(websocket, image_id)
    except WebSocketDisconnect:
        pass
