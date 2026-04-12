from datetime import datetime
from typing import Optional
from uuid import uuid4

from pydantic import BaseModel


class ImageCreate(BaseModel):
    project_id: str
    original_filename: str
    stored_path: str
    status: str = "pending"


class ImageUpdate(BaseModel):
    custom_settings_json: Optional[str] = None


class ImageResponse(BaseModel):
    id: str
    project_id: str
    original_filename: str
    stored_path: str
    status: str
    custom_settings_json: Optional[str]
    error_message: Optional[str]
    created_at: str
    updated_at: str
    effective_settings_json: Optional[str] = None
    has_mask: bool = False
    has_analysis: bool = False


class ImageInDB(BaseModel):
    id: str
    project_id: str
    original_filename: str
    stored_path: str
    status: str
    custom_settings_json: Optional[str]
    error_message: Optional[str]
    created_at: str
    updated_at: str


class ResultResponse(BaseModel):
    id: str
    image_id: str
    mask_path: str
    boundaries_path: str
    metadata_json: str
    duration_seconds: float
    created_at: str


class ResultInDB(BaseModel):
    id: str
    image_id: str
    mask_path: str
    boundaries_path: str
    metadata_json: str
    duration_seconds: float
    embeddings_blob: Optional[bytes]
    created_at: str


class AnalysisResponse(BaseModel):
    image_id: str
    pca_path: str
    attention_path: str
    metadata_json: str
    duration_seconds: float
    created_at: str


def generate_uuid() -> str:
    return str(uuid4())


def get_timestamp() -> str:
    return datetime.utcnow().isoformat()
