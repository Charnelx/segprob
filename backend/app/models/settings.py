from pydantic import BaseModel, Field


class SegmentationConfig(BaseModel):
    device: str = Field(default="cuda", description="Device for DINOv2 inference")
    min_objects: int = Field(
        default=3, ge=1, le=100, description="Minimum number of objects to detect"
    )
    max_objects: int = Field(
        default=15, ge=1, le=100, description="Maximum number of objects to detect"
    )
    patch_size: int = Field(
        default=14, ge=1, le=50, description="Patch size for feature extraction"
    )
    absorb_isolated_islands: bool = Field(
        default=True, description="Whether to absorb isolated islands"
    )
    min_island_ratio: float = Field(
        default=0.005, ge=0.0, le=1.0, description="Minimum island ratio to keep"
    )
    use_dino: bool = Field(default=True, description="Whether to use DINOv2 features")
    dino_model: str = Field(
        default="dinov2_vitb14_reg", description="DINOv2 model variant"
    )
    dino_max_dim: int = Field(
        default=1920, ge=256, le=4096, description="Max dimension for DINOv2 input"
    )
    wormhole_threshold: float = Field(
        default=0.65, ge=0.0, le=1.0, description="Global similarity graph cutoff"
    )
    pde_max_dim: int = Field(
        default=1024, ge=256, le=4096, description="Max dimension for PDE optimization"
    )
    pde_rgb_weight: float = Field(
        default=40.0, ge=0.0, description="PDE weight for RGB edges"
    )
    pde_color_weight: float = Field(
        default=20.0, ge=0.0, description="PDE weight for color edges"
    )
    pde_sem_floor: float = Field(
        default=0.01, ge=0.0, le=1.0, description="PDE semantic floor"
    )
    pde_wall_weight: float = Field(
        default=5.0, ge=0.0, description="PDE wall weight for edge protection"
    )
    pde_edge_spike_threshold: float = Field(
        default=1.2, ge=0.0, description="PDE edge spike threshold"
    )
    use_guided_filtering: bool = Field(
        default=True, description="Whether to use guided filtering"
    )
    gf_radius: int = Field(default=15, ge=1, description="Guided filter search radius")
    gf_eps: float = Field(
        default=1e-4, gt=0.0, description="Guided filter regularization"
    )
    merge_threshold: float = Field(
        default=0.90,
        ge=0.0,
        le=1.0,
        description="Semantic region merge similarity cutoff",
    )
    auto_k: bool = Field(default=True, description="Automatically determine K")
    auto_max_objects: int = Field(
        default=15, ge=1, le=100, description="Max objects for auto K mode"
    )
    eigengap_stability_threshold: float = Field(
        default=0.45, ge=0.0, le=1.0, description="Stability threshold for K estimation"
    )
    refine_boundaries: bool = Field(
        default=False, description="Enable wavefront boundary refinement"
    )
    boundary_smoothness: int = Field(
        default=3, ge=1, le=11, description="Boundary smoothing kernel size"
    )
    wave_max_iters: int = Field(
        default=20, ge=1, le=100, description="Wavefront max iterations"
    )
    wave_entry_threshold: float = Field(
        default=2.0, ge=0.1, description="Wavefront entry threshold"
    )
    wave_min_core_pixels: int = Field(
        default=50, ge=10, description="Wavefront min core pixels"
    )
    wave_min_segment_pixels: int = Field(
        default=100, ge=10, description="Wavefront min segment pixels"
    )
    wave_erosion_radius: int = Field(
        default=8, ge=1, le=32, description="Wavefront erosion radius"
    )
    wave_compactness_threshold: float = Field(
        default=0.08, ge=0.01, le=0.5, description="Wavefront compactness threshold"
    )
    wave_sdf_smooth_radius: int = Field(
        default=60, ge=1, le=200, description="Wavefront SDF smooth radius"
    )
    wave_elastic_alpha: float = Field(
        default=0.6, ge=0.0, le=1.0, description="Wavefront elastic alpha"
    )
    wave_edge_protection: float = Field(
        default=8.0, ge=0.0, description="Wavefront edge protection"
    )

    def to_json(self) -> str:
        return self.model_dump_json()

    @classmethod
    def from_json(cls, json_str: str) -> "SegmentationConfig":
        return cls.model_validate_json(json_str)

    @classmethod
    def default_config(cls) -> "SegmentationConfig":
        return cls()
