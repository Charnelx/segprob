from dataclasses import dataclass


@dataclass
class SegmentationConfig:
    device: str = "cuda"
    merge_threshold: float = 0.90
    auto_k: bool = True  # If True, algorithm organically finds optimal K
    auto_max_objects: int = 15  # Upper safety limit for automatic K-estimation
    min_objects: int = 3  # Used only if auto_k is False
    max_objects: int = 15  # Used only if auto_k is False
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
    pde_wall_weight: float = 5.0  # Penalty multiplier for structural edges
    pde_edge_spike_threshold: float = (
        1.2  # Spikes must be 2x the local average to trigger wall
    )
    use_guided_filtering: bool = True
    gf_radius: int = 15
    gf_eps: float = 1e-4
    eigengap_stability_check: bool = True
    eigengap_stability_threshold: float = 0.45
    refine_boundaries: bool = False
    boundary_smoothness: int = 3
    wave_max_iters: int = 20
    wave_entry_threshold: float = 2.0
    wave_min_core_pixels: int = 50
    wave_min_segment_pixels: int = 100
    wave_erosion_radius: int = 8
    wave_compactness_threshold: float = 0.08
    wave_sdf_smooth_radius: int = 60
    wave_elastic_alpha: float = 0.6
    wave_edge_protection: float = 8.0
    merge_use_diffusion: bool = True
    merge_diffusion_threshold: float = 0.30
    merge_diffusion_cosine_floor: float = 0.55
    merge_diffusion_t: int = 2
    merge_diffusion_eig_floor: float = 0.01
    centroid_collision_threshold: float = 0.85
