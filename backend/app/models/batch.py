from typing import Optional

from pydantic import BaseModel


class BatchJobCreate(BaseModel):
    project_id: str
    image_ids: list[str]
    export_formats: dict[str, bool] = {}


class BatchJobStatus(str):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    CANCELLED = "cancelled"
    ERROR = "error"


class BatchImageResult(BaseModel):
    image_id: str
    status: str
    duration_seconds: Optional[float] = None
    error_message: Optional[str] = None
    num_segments: Optional[int] = None


class BatchJobResponse(BaseModel):
    id: str
    project_id: str
    status: str
    image_ids: list[str]
    export_formats: dict[str, bool]
    progress: int
    total: int
    current_image: Optional[str] = None
    results: dict[str, dict] = {}
    error_msg: Optional[str] = None
    created_at: str
    updated_at: str
