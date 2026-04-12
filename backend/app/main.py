import io
import json

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from numpy import array as np_array
from pathlib import Path
from PIL import Image

from .api import projects, images, export, batch
from .api.websocket import router as ws_router
from .services.database import get_db_connection
from .services.segmenter import colorize_mask, add_labels_to_mask, add_bboxes_to_mask

app = FastAPI(title="segprob API", description="FastAPI backend for segprob web UI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup():
    from .services.database import (
        init_db,
        mark_stale_jobs_on_startup,
        mark_stale_images_on_startup,
    )

    init_db()
    stale_jobs = mark_stale_jobs_on_startup()
    if stale_jobs:
        print(f"[startup] Marked {stale_jobs} stale batch job(s) as error")
    stale_images = mark_stale_images_on_startup()
    if stale_images:
        print(f"[startup] Marked {stale_images} stale image(s) as failed")


app.include_router(projects.router)
app.include_router(images.router)
app.include_router(export.router)
app.include_router(batch.router)
app.include_router(ws_router)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/ready")
def readiness_check():
    """Check if backend is ready to serve requests."""
    try:
        conn = get_db_connection()
        conn.execute("SELECT 1")
        conn.close()
        from fastapi.responses import JSONResponse

        return JSONResponse(content={"ready": True})
    except Exception as e:
        from fastapi.responses import JSONResponse

        return JSONResponse(
            status_code=503,
            content={"ready": False, "error": "database not available"},
        )


@app.get("/api/v1/results/{path:path}")
def serve_result(
    path: str,
    colorize: bool = False,
    show_ids: bool = False,
    show_scores: bool = False,
    show_bboxes: bool = False,
):
    """Serve segmentation result files (masks, boundaries, and analyses)."""
    file_path = Path(f"/code/data/{path}")
    if not file_path.exists():
        return {"error": "File not found"}

    if "/analyses/" in path:
        return FileResponse(path=str(file_path), media_type="image/png")

    if colorize and "/masks/" in path:
        pil_img = Image.open(file_path)
        if pil_img.mode != "L":
            pil_img = pil_img.convert("L")
        mask = np_array(pil_img)
        if mask.ndim != 2:
            mask = mask[:, :, 0]
        colorized = colorize_mask(mask)

        if show_ids or show_scores:
            labels_dict = {}
            parts = path.split("/")
            image_id = None
            if len(parts) >= 3 and parts[2] == "masks":
                image_id = parts[3].replace(".png", "")

            similarity_scores = {}
            if image_id:
                conn = get_db_connection()
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT metadata_json FROM results WHERE image_id = ?",
                    (image_id,),
                )
                row = cursor.fetchone()
                conn.close()
                if row and row["metadata_json"]:
                    metadata = json.loads(row["metadata_json"])
                    similarity_scores = metadata.get("similarity_scores", {})

            if show_scores and similarity_scores:
                for segment_id, value in similarity_scores.items():
                    if isinstance(value, dict):
                        score = value.get("score", 0)
                        best_n = value.get("best_n")
                        if best_n is not None:
                            labels_dict[int(segment_id)] = f"{score:.2f}->{best_n}"
                    elif isinstance(value, (int, float)):
                        labels_dict[int(segment_id)] = f"{value:.2f}"
            elif show_ids:
                for segment_id in range(0, int(mask.max()) + 1):
                    labels_dict[segment_id] = str(segment_id)

            if labels_dict:
                colorized = add_labels_to_mask(mask, colorized, labels_dict)

        if show_bboxes:
            colorized = add_bboxes_to_mask(mask, colorized)

        img_bytes = io.BytesIO()
        Image.fromarray(colorized).save(img_bytes, format="PNG")
        img_bytes.seek(0)
        return Response(content=img_bytes.read(), media_type="image/png")

    return FileResponse(path=str(file_path), media_type="image/png")
