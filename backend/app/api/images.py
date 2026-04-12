import json
import shutil
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from ..models.image import (
    ImageResponse,
    ResultResponse,
    generate_uuid,
    get_timestamp,
)
from ..services.database import get_db_connection
from ..services.storage import StorageService

router = APIRouter(prefix="/api/v1", tags=["images"])

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def get_project_settings(project_id: str) -> dict:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT settings_json FROM projects WHERE id = ?", (project_id,))
    row = cursor.fetchone()
    conn.close()
    if row:
        return json.loads(row["settings_json"])
    return {}


def row_to_image_response(
    row,
    project_settings_json: Optional[str] = None,
    has_mask: bool = False,
    has_analysis: bool = False,
) -> ImageResponse:
    effective_settings = (
        row["custom_settings_json"]
        if row["custom_settings_json"]
        else project_settings_json
    )
    return ImageResponse(
        id=row["id"],
        project_id=row["project_id"],
        original_filename=row["original_filename"],
        stored_path=row["stored_path"],
        status=row["status"],
        custom_settings_json=row["custom_settings_json"],
        error_message=row["error_message"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        effective_settings_json=effective_settings,
        has_mask=has_mask,
        has_analysis=has_analysis,
    )


@router.post(
    "/projects/{project_id}/images",
    response_model=ImageResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_image(project_id: str, file: UploadFile = File(...)):
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT id FROM projects WHERE id = ?", (project_id,))
    if not cursor.fetchone():
        conn.close()
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Project not found"
        )

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        conn.close()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format. Allowed: {', '.join(ALLOWED_EXTENSIONS)}",
        )

    image_id = generate_uuid()
    timestamp = get_timestamp()

    temp_path = f"/tmp/{image_id}{ext}"
    with open(temp_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    stored_path = StorageService.store_image(
        project_id, image_id, file.filename, temp_path
    )
    Path(temp_path).unlink()

    cursor.execute(
        """
        INSERT INTO images (id, project_id, original_filename, stored_path, status, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            image_id,
            project_id,
            file.filename,
            stored_path,
            "pending",
            timestamp,
            timestamp,
        ),
    )
    conn.commit()

    cursor.execute(
        "UPDATE projects SET updated_at = ? WHERE id = ?", (timestamp, project_id)
    )
    conn.commit()

    cursor.execute("SELECT * FROM images WHERE id = ?", (image_id,))
    row = cursor.fetchone()
    conn.close()

    project_settings = get_project_settings(project_id)
    return row_to_image_response(row, json.dumps(project_settings), has_mask=False)


@router.get("/projects/{project_id}/images", response_model=List[ImageResponse])
def list_images(project_id: str):
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT id FROM projects WHERE id = ?", (project_id,))
    if not cursor.fetchone():
        conn.close()
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Project not found"
        )

    cursor.execute(
        "SELECT * FROM images WHERE project_id = ? ORDER BY created_at DESC",
        (project_id,),
    )
    rows = cursor.fetchall()

    project_settings = get_project_settings(project_id)
    project_settings_json = json.dumps(project_settings)
    masks_dir = StorageService.get_masks_dir(project_id)
    conn.close()

    return [
        row_to_image_response(
            row,
            project_settings_json,
            has_mask=(masks_dir / f"{row['id']}.png").exists(),
            has_analysis=StorageService.has_analysis(project_id, row["id"]),
        )
        for row in rows
    ]


@router.get("/images/{image_id}", response_model=ImageResponse)
def get_image(image_id: str):
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM images WHERE id = ?", (image_id,))
    row = cursor.fetchone()
    if not row:
        conn.close()
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Image not found"
        )

    project_settings = get_project_settings(row["project_id"])
    project_settings_json = json.dumps(project_settings)
    masks_dir = StorageService.get_masks_dir(row["project_id"])
    conn.close()

    return row_to_image_response(
        row,
        project_settings_json,
        has_mask=(masks_dir / f"{image_id}.png").exists(),
        has_analysis=StorageService.has_analysis(row["project_id"], image_id),
    )


@router.patch("/images/{image_id}", response_model=ImageResponse)
def update_image(image_id: str, custom_settings_json: Optional[str] = None):
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM images WHERE id = ?", (image_id,))
    row = cursor.fetchone()
    if not row:
        conn.close()
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Image not found"
        )

    timestamp = get_timestamp()

    if custom_settings_json is not None:
        cursor.execute(
            "UPDATE images SET custom_settings_json = ?, updated_at = ? WHERE id = ?",
            (custom_settings_json, timestamp, image_id),
        )
    else:
        cursor.execute(
            "UPDATE images SET custom_settings_json = NULL, updated_at = ? WHERE id = ?",
            (timestamp, image_id),
        )

    conn.commit()
    cursor.execute("SELECT * FROM images WHERE id = ?", (image_id,))
    row = cursor.fetchone()

    project_settings = get_project_settings(row["project_id"])
    project_settings_json = json.dumps(project_settings)
    masks_dir = StorageService.get_masks_dir(row["project_id"])
    conn.close()

    return row_to_image_response(
        row,
        project_settings_json,
        has_mask=(masks_dir / f"{image_id}.png").exists(),
        has_analysis=StorageService.has_analysis(row["project_id"], image_id),
    )


@router.delete("/images/{image_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_image(image_id: str):
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT project_id FROM images WHERE id = ?", (image_id,))
    row = cursor.fetchone()
    if not row:
        conn.close()
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Image not found"
        )

    project_id = row["project_id"]

    cursor.execute("DELETE FROM images WHERE id = ?", (image_id,))
    conn.commit()
    conn.close()

    StorageService.delete_image_files(project_id, image_id)


@router.delete("/images/bulk", status_code=status.HTTP_204_NO_CONTENT)
def delete_images_bulk(image_ids: List[str]):
    conn = get_db_connection()
    cursor = conn.cursor()

    for image_id in image_ids:
        cursor.execute("SELECT project_id FROM images WHERE id = ?", (image_id,))
        row = cursor.fetchone()
        if row:
            project_id = row["project_id"]
            cursor.execute("DELETE FROM images WHERE id = ?", (image_id,))
            StorageService.delete_image_files(project_id, image_id)

    conn.commit()
    conn.close()


@router.get("/images/{image_id}/download")
def download_image(image_id: str):
    from fastapi.responses import FileResponse

    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute(
        "SELECT stored_path, original_filename FROM images WHERE id = ?", (image_id,)
    )
    row = cursor.fetchone()
    conn.close()

    if not row:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Image not found"
        )

    file_path = Path(row["stored_path"])
    if not file_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Image file not found"
        )

    return FileResponse(
        path=str(file_path),
        filename=row["original_filename"],
        media_type=f"image/{file_path.suffix[1:]}",
    )


@router.get("/images/{image_id}/result", response_model=Optional[ResultResponse])
def get_image_result(image_id: str):
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM results WHERE image_id = ?", (image_id,))
    row = cursor.fetchone()
    conn.close()

    if not row:
        return None

    return ResultResponse(
        id=row["id"],
        image_id=row["image_id"],
        mask_path=row["mask_path"],
        boundaries_path=row["boundaries_path"],
        metadata_json=row["metadata_json"],
        duration_seconds=row["duration_seconds"],
        created_at=row["created_at"],
    )


@router.get("/images/{image_id}/mask-raw")
def get_mask_raw(image_id: str):
    """Return raw mask PNG bytes for client-side editing."""
    from fastapi.responses import FileResponse

    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT project_id FROM images WHERE id = ?", (image_id,))
    row = cursor.fetchone()
    conn.close()

    if not row:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Image not found"
        )

    project_id = row["project_id"]
    mask_path = StorageService.get_masks_dir(project_id) / f"{image_id}.png"

    if not mask_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Mask not found"
        )

    return FileResponse(
        path=str(mask_path),
        media_type="image/png",
        headers={"Content-Disposition": f"inline; filename={image_id}_mask.png"},
    )


@router.post("/images/{image_id}/mask", status_code=status.HTTP_204_NO_CONTENT)
def save_mask(image_id: str, file: UploadFile = File(...)):
    """Save edited mask PNG, overwriting the original."""
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT project_id FROM images WHERE id = ?", (image_id,))
    row = cursor.fetchone()
    conn.close()

    if not row:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Image not found"
        )

    project_id = row["project_id"]

    if file.content_type != "image/png":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PNG files are accepted",
        )

    mask_data = file.file.read()
    mask_path = StorageService.get_masks_dir(project_id) / f"{image_id}.png"
    mask_path.write_bytes(mask_data)

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE images SET updated_at = ? WHERE id = ?",
        (get_timestamp(), image_id),
    )
    conn.commit()
    conn.close()
