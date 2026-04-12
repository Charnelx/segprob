import asyncio
import io
import json
import time
import zipfile
from pathlib import Path
from typing import Any, Dict

import numpy as np
from fastapi import APIRouter, HTTPException, status
from fastapi.responses import StreamingResponse
from PIL import Image

from ..models.batch import BatchJobCreate
from ..services.database import (
    create_batch_job,
    get_batch_job,
    get_db_connection,
    list_active_batch_jobs,
    update_batch_job,
)
from ..services.segmenter import SegmentationService, colorize_mask
from ..services.storage import StorageService
from .export import (
    ExportFormats,
    generate_coco_annotation,
    generate_yolo_annotation,
    get_file_path_from_url,
)

router = APIRouter(prefix="/api/v1/batch", tags=["batch"])


def _build_batch_export_zip(
    image_ids: list[str],
    formats: dict[str, bool],
    project_id: str,
    results_map: dict[str, dict],
) -> Path:
    """Build a ZIP file containing export data for all processed images.

    Returns the path to the temporary ZIP file.
    """
    export_fmts = ExportFormats(**{k: v for k, v in formats.items()})

    tmp_path = Path(f"/tmp/batch_export_{int(time.time())}.zip")

    with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for img_id in image_ids:
            img_result = results_map.get(img_id, {})
            if img_result.get("status") != "completed":
                continue

            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM images WHERE id = ?", (img_id,))
            image_row = cursor.fetchone()
            if not image_row:
                conn.close()
                continue

            cursor.execute("SELECT * FROM results WHERE image_id = ?", (img_id,))
            result_row = cursor.fetchone()
            conn.close()
            if not result_row:
                continue

            metadata = json.loads(result_row["metadata_json"])
            dirname = image_row["original_filename"].rsplit(".", 1)[0]

            if export_fmts.png_mask and result_row["mask_path"]:
                mask_path = get_file_path_from_url(result_row["mask_path"])
                if mask_path and mask_path.exists():
                    pil_img = Image.open(mask_path)
                    if pil_img.mode != "L":
                        pil_img = pil_img.convert("L")
                    mask = np.array(pil_img)
                    colorized = colorize_mask(mask)
                    mask_bytes = io.BytesIO()
                    Image.fromarray(colorized).save(mask_bytes, format="PNG")
                    zf.writestr(f"{dirname}/mask.png", mask_bytes.getvalue())

            if export_fmts.png_boundary and result_row["boundaries_path"]:
                boundary_path = get_file_path_from_url(result_row["boundaries_path"])
                if boundary_path and boundary_path.exists():
                    zf.writestr(f"{dirname}/boundary.png", boundary_path.read_bytes())

            if export_fmts.coco_json and result_row["mask_path"]:
                mask_file = get_file_path_from_url(result_row["mask_path"])
                if mask_file:
                    pil_img = Image.open(mask_file)
                    if pil_img.mode != "L":
                        pil_img = pil_img.convert("L")
                    mask = np.array(pil_img)
                    coco = generate_coco_annotation(
                        img_id, image_row["stored_path"], mask, metadata
                    )
                    zf.writestr(
                        f"{dirname}/annotations.json",
                        json.dumps(coco, indent=2).encode(),
                    )

            if export_fmts.yolo_txt and result_row["mask_path"]:
                mask_file = get_file_path_from_url(result_row["mask_path"])
                if mask_file:
                    pil_img = Image.open(mask_file)
                    if pil_img.mode != "L":
                        pil_img = pil_img.convert("L")
                    mask = np.array(pil_img)
                    yolo_lines = generate_yolo_annotation(
                        mask, image_row["stored_path"]
                    )
                    zf.writestr(f"{dirname}/labels.txt", "\n".join(yolo_lines).encode())

            if export_fmts.crops:
                crops_dir = StorageService.get_crops_dir(project_id, img_id)
                if crops_dir.exists():
                    for crop_file in crops_dir.glob("segment_*.png"):
                        zf.writestr(
                            f"{dirname}/crops/{crop_file.name}",
                            crop_file.read_bytes(),
                        )

            zf.writestr(
                f"{dirname}/metadata.json",
                json.dumps(
                    {
                        "image_id": img_id,
                        "num_segments": metadata.get("num_segments", 0),
                        "eigengap_value": metadata.get("eigengap_value", 0),
                    },
                    indent=2,
                ).encode(),
            )

        zf.writestr(
            "metadata.json",
            json.dumps(
                {
                    "project_id": project_id,
                    "images_count": len(image_ids),
                    "processed_count": sum(
                        1
                        for r in results_map.values()
                        if r.get("status") == "completed"
                    ),
                    "error_count": sum(
                        1 for r in results_map.values() if r.get("status") == "failed"
                    ),
                },
                indent=2,
            ).encode(),
        )

    return tmp_path


async def _run_batch_job(job_id: str):
    """Background worker that processes images sequentially."""
    try:
        job = get_batch_job(job_id)
        if not job:
            return

        image_ids = json.loads(job["image_ids"])
        export_formats = json.loads(job["export_formats"])
        project_id = job["project_id"]
        results: Dict[str, Any] = {}
        progress = 0
        error_count = 0

        update_batch_job(job_id, status="running")

        service = SegmentationService()

        for img_id in image_ids:
            job = get_batch_job(job_id)
            if job and job["cancel_requested"]:
                break

            update_batch_job(job_id, current_image=img_id)

            try:
                conn = get_db_connection()
                cursor = conn.cursor()
                cursor.execute(
                    """
                    SELECT i.*, p.settings_json as project_settings_json
                    FROM images i
                    JOIN projects p ON i.project_id = p.id
                    WHERE i.id = ?
                    """,
                    (img_id,),
                )
                row = cursor.fetchone()
                conn.close()

                if not row:
                    results[img_id] = {
                        "status": "failed",
                        "error_message": "Image not found",
                    }
                    error_count += 1
                    continue

                if row["status"] == "processing":
                    results[img_id] = {
                        "status": "failed",
                        "error_message": "Image is already being processed",
                    }
                    error_count += 1
                    continue

                image_path = row["stored_path"]
                project_settings = json.loads(row["project_settings_json"])
                custom_settings = (
                    json.loads(row["custom_settings_json"])
                    if row["custom_settings_json"]
                    else {}
                )
                effective_settings = {**project_settings, **custom_settings}

                from segprob.config import SegmentationConfig

                allowed_keys = SegmentationConfig.__dataclass_fields__.keys()
                filtered_settings = {
                    k: v for k, v in effective_settings.items() if k in allowed_keys
                }
                config = SegmentationConfig(**filtered_settings)

                start_time = time.time()
                (
                    label_map,
                    boundaries,
                    metadata,
                    similarity_scores,
                ) = await asyncio.to_thread(service.segment_image, image_path, config)
                duration = time.time() - start_time

                await asyncio.to_thread(
                    service.save_results,
                    project_id=project_id,
                    image_id=img_id,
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
                        project_id,
                        img_id,
                        label_map,
                        metadata["num_segments"],
                    )

                results[img_id] = {
                    "status": "completed",
                    "duration_seconds": round(duration, 2),
                    "num_segments": metadata.get("num_segments", 0),
                    "eigengap_value": metadata.get("eigengap_value", 0),
                }

            except Exception as e:
                try:
                    await asyncio.to_thread(service.save_error, img_id, str(e))
                except Exception:
                    pass
                results[img_id] = {
                    "status": "failed",
                    "error_message": str(e),
                }
                error_count += 1

            progress += 1
            update_batch_job(
                job_id,
                progress=progress,
                results=json.dumps(results),
            )

        job = get_batch_job(job_id)
        if job and job["cancel_requested"]:
            update_batch_job(
                job_id,
                status="cancelled",
                current_image=None,
                results=json.dumps(results),
            )
            return

        has_formats = any(export_formats.values())
        completed_count = sum(
            1 for r in results.values() if r.get("status") == "completed"
        )

        if has_formats and completed_count > 0:
            try:
                _build_batch_export_zip(image_ids, export_formats, project_id, results)
            except Exception as e:
                print(f"[batch] Error building export ZIP: {e}")

        update_batch_job(
            job_id,
            status="done",
            current_image=None,
            results=json.dumps(results),
        )

    except Exception as e:
        print(f"[batch] Worker crashed for job {job_id}: {e}")
        update_batch_job(
            job_id,
            status="error",
            error_msg=str(e),
            current_image=None,
        )


@router.post("/segment")
async def create_batch_segment(payload: BatchJobCreate):
    active = list_active_batch_jobs(project_id=payload.project_id)
    if active:
        for job in active:
            update_batch_job(
                job["id"],
                status="cancelled",
                cancel_requested=1,
                error_msg="Superseded by new batch job",
            )

    if len(payload.image_ids) < 2:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least 2 images are required for batch processing",
        )

    job_id = f"batch_{int(time.time())}"
    create_batch_job(
        job_id=job_id,
        project_id=payload.project_id,
        image_ids=payload.image_ids,
        export_formats=payload.export_formats,
    )

    asyncio.create_task(_run_batch_job(job_id))

    return {
        "job_id": job_id,
        "total": len(payload.image_ids),
    }


@router.get("/{job_id}")
def get_batch_job_status(job_id: str):
    job = get_batch_job(job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Batch job not found",
        )

    image_ids = json.loads(job["image_ids"])
    results = json.loads(job["results"]) if job["results"] else {}

    return {
        "id": job["id"],
        "project_id": job["project_id"],
        "status": job["status"],
        "progress": job["progress"],
        "total": len(image_ids),
        "current_image": job["current_image"],
        "results": results,
        "error_msg": job["error_msg"],
        "created_at": job["created_at"],
        "updated_at": job["updated_at"],
    }


@router.post("/{job_id}/cancel")
def cancel_batch_job(job_id: str):
    job = get_batch_job(job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Batch job not found",
        )

    if job["status"] not in ("pending", "running"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Cannot cancel job with status '{job['status']}'",
        )

    update_batch_job(job_id, cancel_requested=1)

    return {"status": "cancelling", "message": "Cancellation requested"}


@router.get("/{job_id}/export")
def download_batch_export(job_id: str):
    job = get_batch_job(job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Batch job not found",
        )

    if job["status"] != "done":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Export is only available for completed jobs",
        )

    image_ids = json.loads(job["image_ids"])
    export_formats = json.loads(job["export_formats"])
    results = json.loads(job["results"]) if job["results"] else {}

    zip_path = _build_batch_export_zip(
        image_ids, export_formats, job["project_id"], results
    )

    if not zip_path.exists():
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Export file not found",
        )

    def iterfile():
        with open(zip_path, "rb") as f:
            yield from f
        zip_path.unlink(missing_ok=True)

    filename = f"batch_export_{job_id}.zip"
    return StreamingResponse(
        iterfile(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
