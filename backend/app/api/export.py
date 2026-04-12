import io
import json
import zipfile
from pathlib import Path
from typing import List

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, status
from fastapi.responses import Response
from pydantic import BaseModel

from PIL import Image, ImageDraw, ImageFont

from ..services.database import get_db_connection
from ..services.segmenter import colorize_mask
from ..services.storage import StorageService


def get_file_path_from_url(url_path: str) -> Path | None:
    result = StorageService.url_to_file_path(url_path)
    if result:
        return result
    return Path(url_path) if url_path else None


router = APIRouter(prefix="/api/v1", tags=["export"])


class ExportFormats(BaseModel):
    png_mask: bool = False
    png_boundary: bool = False
    png_bbox: bool = False
    coco_json: bool = False
    yolo_txt: bool = False
    crops: bool = False


def mask_to_bboxes(mask: np.ndarray) -> List[List[int]]:
    bboxes = []
    for segment_id in range(1, int(mask.max()) + 1):
        seg_mask = mask == segment_id
        if not seg_mask.any():
            continue
        rows, cols = np.where(seg_mask)
        x, y = int(cols.min()), int(rows.min())
        w = int(cols.max() - x + 1)
        h = int(rows.max() - y + 1)
        bboxes.append([x, y, w, h])
    return bboxes


def mask_to_contours(mask: np.ndarray, segment_id: int) -> List[List[float]]:
    seg_mask = (mask == segment_id).astype(np.uint8) * 255
    contours, _ = cv2.findContours(seg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in contours:
        if cv2.contourArea(contour) > 4:
            polygons.append(contour.flatten().tolist())
    return polygons


def draw_bboxes_on_image(
    image: Image.Image, mask: np.ndarray, threshold: int = -1
) -> bytes:
    num_segments = int(mask.max()) + 1
    if threshold >= 0 and num_segments > threshold:
        return b""

    from matplotlib import cm
    from scipy.ndimage import label

    turbo = cm.get_cmap("turbo")

    img = image.convert("RGBA")
    draw = ImageDraw.Draw(img)

    dynamic_font_size = max(10, min(img.height, img.width) // 40)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", dynamic_font_size
        )
    except Exception:
        font = ImageFont.load_default()

    for seg_id in range(1, num_segments):
        seg_mask = (mask == seg_id).astype(np.uint8)
        if not seg_mask.any():
            continue

        labeled, n_components = label(seg_mask)

        color = turbo(seg_id / max(num_segments - 1, 1))
        r, g, b = int(color[0] * 255), int(color[1] * 255), int(color[2] * 255)

        for comp_id in range(1, n_components + 1):
            comp_mask = labeled == comp_id
            rows, cols = np.where(comp_mask)
            x_min, y_min = int(cols.min()), int(rows.min())
            x_max, y_max = int(cols.max()), int(rows.max())

            draw.rectangle(
                [x_min - 2, y_min - 2, x_max + 2, y_max + 2],
                outline=(0, 0, 0, 100),
                width=4,
            )
            draw.rectangle(
                [x_min, y_min, x_max, y_max],
                outline=(r, g, b, 255),
                width=2,
            )

            label_text = str(seg_id)
            text_bbox = draw.textbbox((0, 0), label_text, font=font)
            tw = text_bbox[2] - text_bbox[0]
            th = text_bbox[3] - text_bbox[1]
            lx, ly = x_min + 3, y_min + 3

            draw.rectangle(
                [lx - 2, ly - 2, lx + tw + 2, ly + th + 2],
                fill=(0, 0, 0, 180),
            )
            draw.text((lx, ly), label_text, fill=(255, 255, 255, 255), font=font)

    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def mask_to_polygons(mask: np.ndarray) -> List[List[int]]:
    polygons = []
    for segment_id in range(1, int(mask.max()) + 1):
        segment_mask = mask == segment_id
        if not segment_mask.any():
            continue

        rows = np.any(segment_mask, axis=1)
        cols = np.any(segment_mask, axis=0)
        y_min, y_max = np.where(rows)[0][[0, -1]]
        x_min, x_max = np.where(cols)[0][[0, -1]]

        polygon = [
            int(x_min),
            int(y_min),
            int(x_max),
            int(y_min),
            int(x_max),
            int(y_max),
            int(x_min),
            int(y_max),
        ]
        polygons.append(polygon)

    return polygons


def generate_coco_annotation(
    image_id: str, image_path: str, mask: np.ndarray, metadata: dict
) -> dict:
    image = Image.open(image_path)
    width, height = image.size
    bboxes = mask_to_bboxes(mask)

    annotations = []
    for segment_id in range(1, metadata.get("num_segments", 0) + 1):
        contours = mask_to_contours(mask, segment_id)
        if segment_id - 1 < len(bboxes) and contours:
            annotations.append(
                {
                    "id": segment_id,
                    "image_id": image_id,
                    "category_id": 0,
                    "segmentation": contours,
                    "bbox": bboxes[segment_id - 1],
                    "area": int((mask == segment_id).sum()),
                    "iscrowd": 0,
                }
            )

    return {
        "images": [
            {
                "id": image_id,
                "file_name": Path(image_path).name,
                "width": width,
                "height": height,
            }
        ],
        "annotations": annotations,
        "categories": [{"id": 0, "name": "segment", "supercategory": "object"}],
    }


def generate_yolo_annotation(mask: np.ndarray, image_path: str) -> List[str]:
    image = Image.open(image_path)
    width, height = image.size
    bboxes = mask_to_bboxes(mask)

    lines = []
    for i, bbox in enumerate(bboxes):
        x_c = (bbox[0] + bbox[2] / 2) / width
        y_c = (bbox[1] + bbox[3] / 2) / height
        w = bbox[2] / width
        h = bbox[3] / height
        line = f"0 {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}"
        lines.append(line)

    return lines


@router.post("/images/{image_id}/export")
def export_image(image_id: str, formats: ExportFormats):
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM images WHERE id = ?", (image_id,))
    image_row = cursor.fetchone()
    if not image_row:
        conn.close()
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Image not found"
        )

    cursor.execute("SELECT * FROM results WHERE image_id = ?", (image_id,))
    result_row = cursor.fetchone()
    if not result_row:
        conn.close()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No segmentation results to export",
        )

    project_id = image_row["project_id"]
    metadata = json.loads(result_row["metadata_json"])
    conn.close()

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        if formats.png_mask and result_row["mask_path"]:
            mask_path = get_file_path_from_url(result_row["mask_path"])
            if mask_path and mask_path.exists():
                pil_img = Image.open(mask_path)
                if pil_img.mode != "L":
                    pil_img = pil_img.convert("L")
                mask = np.array(pil_img)
                colorized = colorize_mask(mask)
                mask_bytes = io.BytesIO()
                Image.fromarray(colorized).save(mask_bytes, format="PNG")
                zf.writestr("mask.png", mask_bytes.getvalue())

        if formats.png_boundary and result_row["boundaries_path"]:
            boundary_path = get_file_path_from_url(result_row["boundaries_path"])
            if boundary_path and boundary_path.exists():
                zf.writestr("boundary.png", boundary_path.read_bytes())

        if formats.png_bbox and result_row["mask_path"]:
            mask_file = get_file_path_from_url(result_row["mask_path"])
            if mask_file and mask_file.exists():
                pil_img = Image.open(mask_file)
                if pil_img.mode != "L":
                    pil_img = pil_img.convert("L")
                mask = np.array(pil_img)
                orig_path = Path(image_row["stored_path"])
                if orig_path.exists():
                    orig_image = Image.open(orig_path)
                    bbox_overlay = draw_bboxes_on_image(orig_image, mask)
                    if bbox_overlay:
                        zf.writestr("bbox_overlay.png", bbox_overlay)

        if formats.coco_json:
            mask_file = get_file_path_from_url(result_row["mask_path"])
            if mask_file:
                pil_img = Image.open(mask_file)
                if pil_img.mode != "L":
                    pil_img = pil_img.convert("L")
                mask = np.array(pil_img)
                coco = generate_coco_annotation(
                    image_id, image_row["stored_path"], mask, metadata
                )
                zf.writestr("annotations.json", json.dumps(coco, indent=2).encode())

        if formats.yolo_txt:
            mask_file = get_file_path_from_url(result_row["mask_path"])
            if mask_file:
                pil_img = Image.open(mask_file)
                if pil_img.mode != "L":
                    pil_img = pil_img.convert("L")
                mask = np.array(pil_img)
                yolo_lines = generate_yolo_annotation(mask, image_row["stored_path"])
                zf.writestr("labels.txt", "\n".join(yolo_lines).encode())

        if formats.crops:
            crops_dir = Path(f"/app/data/projects/{project_id}/crops/{image_id}")
            if crops_dir.exists():
                for crop_file in crops_dir.glob("segment_*.png"):
                    zf.writestr(f"crops/{crop_file.name}", crop_file.read_bytes())

        zf.writestr(
            "metadata.json",
            json.dumps(
                {
                    "image_id": image_id,
                    "num_segments": metadata.get("num_segments", 0),
                    "eigengap_value": metadata.get("eigengap_value", 0),
                    "export_timestamp": status.HTTP_200_OK,
                },
                indent=2,
            ).encode(),
        )

    zip_buffer.seek(0)
    return Response(
        content=zip_buffer.read(),
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="export-{image_id}.zip"'
        },
    )


@router.post("/projects/{project_id}/export")
def batch_export(project_id: str, formats: ExportFormats):
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT id FROM projects WHERE id = ?", (project_id,))
    if not cursor.fetchone():
        conn.close()
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Project not found"
        )

    cursor.execute(
        """
        SELECT i.*, r.mask_path, r.boundaries_path, r.metadata_json
        FROM images i
        LEFT JOIN results r ON i.id = r.image_id
        WHERE i.project_id = ? AND i.status = 'completed'
    """,
        (project_id,),
    )
    images = cursor.fetchall()
    conn.close()

    if not images:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No images with segmentation results",
        )

    timestamp = status.HTTP_200_OK
    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for image_row in images:
            image_id = image_row["id"]
            image_path = image_row["stored_path"]
            orig_path = Path(image_path)
            dirname = orig_path.stem

            if orig_path.exists():
                zf.writestr(f"images/{orig_path.name}", orig_path.read_bytes())

            if formats.png_mask and image_row["mask_path"]:
                mask_path = get_file_path_from_url(image_row["mask_path"])
                if mask_path and mask_path.exists():
                    pil_img = Image.open(mask_path)
                    if pil_img.mode != "L":
                        pil_img = pil_img.convert("L")
                    mask = np.array(pil_img)
                    colorized = colorize_mask(mask)
                    mask_bytes = io.BytesIO()
                    Image.fromarray(colorized).save(mask_bytes, format="PNG")
                    zf.writestr(f"masks/{dirname}.png", mask_bytes.getvalue())

            if formats.png_boundary and image_row["boundaries_path"]:
                boundary_path = get_file_path_from_url(image_row["boundaries_path"])
                if boundary_path and boundary_path.exists():
                    zf.writestr(f"boundaries/{dirname}.png", boundary_path.read_bytes())

            if formats.png_bbox and image_row["mask_path"]:
                mask_file = get_file_path_from_url(image_row["mask_path"])
                if mask_file and mask_file.exists():
                    pil_img = Image.open(mask_file)
                    if pil_img.mode != "L":
                        pil_img = pil_img.convert("L")
                    mask = np.array(pil_img)
                    if orig_path.exists():
                        orig_image = Image.open(orig_path)
                        bbox_overlay = draw_bboxes_on_image(orig_image, mask)
                        if bbox_overlay:
                            zf.writestr(f"bbox_overlays/{dirname}.png", bbox_overlay)

            if formats.coco_json and image_row["mask_path"]:
                mask_file = get_file_path_from_url(image_row["mask_path"])
                if mask_file:
                    pil_mask = Image.open(mask_file)
                    if pil_mask.mode != "L":
                        pil_mask = pil_mask.convert("L")
                    mask = np.array(pil_mask)
                    metadata = json.loads(image_row["metadata_json"])
                    coco = generate_coco_annotation(
                        image_id, image_path, mask, metadata
                    )
                    zf.writestr(
                        f"coco/{dirname}.json", json.dumps(coco, indent=2).encode()
                    )

            if formats.yolo_txt and image_row["mask_path"]:
                mask_file = get_file_path_from_url(image_row["mask_path"])
                if mask_file:
                    pil_mask = Image.open(mask_file)
                    if pil_mask.mode != "L":
                        pil_mask = pil_mask.convert("L")
                    mask = np.array(pil_mask)
                    yolo_lines = generate_yolo_annotation(mask, image_path)
                    zf.writestr(f"yolo/{dirname}.txt", "\n".join(yolo_lines).encode())

            if formats.crops:
                crops_dir = Path(f"/app/data/projects/{project_id}/crops/{image_id}")
                if crops_dir.exists():
                    for crop_file in crops_dir.glob("segment_*.png"):
                        zf.writestr(
                            f"crops/{dirname}/{crop_file.name}", crop_file.read_bytes()
                        )

        zf.writestr(
            "metadata.json",
            json.dumps(
                {
                    "project_id": project_id,
                    "export_timestamp": timestamp,
                    "images_count": len(images),
                },
                indent=2,
            ).encode(),
        )

    zip_buffer.seek(0)
    return Response(
        content=zip_buffer.read(),
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="export-{project_id}-{timestamp}.zip"'
        },
    )
