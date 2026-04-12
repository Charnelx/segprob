from datetime import datetime
from typing import Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class SegmentationSettings(BaseModel):
    device: str = "cuda"
    min_objects: int = 3
    max_objects: int = 15
    patch_size: int = 14
    absorb_isolated_islands: bool = True
    min_island_ratio: float = 0.005
    use_dino: bool = True
    dino_model: str = "dinov2_vitb14_reg"
    dino_max_dim: int = 1920
    wormhole_threshold: float = 0.65
    pde_max_dim: int = 1024
    pde_rgb_weight: float = 40.0
    pde_color_weight: float = 20.0
    pde_sem_floor: float = 0.01
    use_guided_filtering: bool = True
    gf_radius: int = 15
    gf_eps: float = 1e-4
    merge_threshold: float = 0.90

    def to_json(self) -> str:
        return self.model_dump_json()


class ProjectCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    description: Optional[str] = None
    settings: Optional[SegmentationSettings] = None


class ProjectUpdate(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=255)
    description: Optional[str] = None
    settings: Optional[SegmentationSettings] = None


class ProjectResponse(BaseModel):
    id: str
    name: str
    description: Optional[str]
    settings_json: str
    created_at: str
    updated_at: str
    image_count: int = 0


class ProjectInDB(BaseModel):
    id: str
    name: str
    description: Optional[str]
    settings_json: str
    created_at: str
    updated_at: str


def generate_uuid() -> str:
    return str(uuid4())


def get_timestamp() -> str:
    return datetime.utcnow().isoformat()
