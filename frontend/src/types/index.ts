export interface SegmentationSettings {
  device: string
  auto_k: boolean
  auto_max_objects: number
  min_objects: number
  max_objects: number
  patch_size: number
  absorb_isolated_islands: boolean
  min_island_ratio: number
  use_dino: boolean
  dino_model: string
  dino_max_dim: number
  wormhole_threshold: number
  pde_max_dim: number
  pde_rgb_weight: number
  pde_color_weight: number
  pde_sem_floor: number
  pde_wall_weight: number
  pde_edge_spike_threshold: number
  use_guided_filtering: boolean
  gf_radius: number
  gf_eps: number
  merge_threshold: number
  eigengap_stability_threshold: number
  refine_boundaries: boolean
  boundary_smoothness: number
  wave_max_iters: number
  wave_entry_threshold: number
  wave_min_core_pixels: number
  wave_min_segment_pixels: number
  wave_erosion_radius: number
  wave_compactness_threshold: number
  wave_sdf_smooth_radius: number
  wave_elastic_alpha: number
  wave_edge_protection: number
  eigengap_stability_check: boolean
  centroid_collision_threshold: number
  merge_use_diffusion: boolean
  merge_diffusion_threshold: number
  merge_diffusion_cosine_floor: number
  merge_diffusion_t: number
  merge_diffusion_eig_floor: number
}

export interface Project {
  id: string
  name: string
  description?: string
  settings_json: string
  created_at: string
  updated_at: string
  image_count: number
}

export interface Image {
  id: string
  project_id: string
  original_filename: string
  stored_path: string
  status: 'pending' | 'processing' | 'completed' | 'failed'
  custom_settings_json?: string
  error_message?: string
  created_at: string
  updated_at: string
  effective_settings_json?: string
  has_mask: boolean
  has_analysis: boolean
}

export interface Result {
  id: string
  image_id: string
  mask_path: string
  boundaries_path: string
  metadata_json: string
  duration_seconds: number
  created_at: string
}

export interface ExportFormats {
  png_mask: boolean
  png_boundary: boolean
  coco_json: boolean
  yolo_txt: boolean
  crops: boolean
}

export type ViewMode = 'original' | 'mask' | 'boundary' | 'pca' | 'attention'

export type EditTool = 'none' | 'pipette' | 'brush' | 'merge'

export type BrushShape = 'circle' | 'square'

export interface AnalysisResult {
  image_id: string
  pca_path: string
  attention_path: string
  metadata_json: string
  duration_seconds: number
  created_at: string
}

export interface BatchImageResult {
  image_id: string
  status: string
  duration_seconds?: number
  error_message?: string
  num_segments?: number
}

export interface BatchJob {
  id: string
  project_id: string
  status: 'pending' | 'running' | 'done' | 'cancelled' | 'error'
  progress: number
  total: number
  current_image: string | null
  results: Record<string, BatchImageResult>
  error_msg: string | null
  created_at: string
  updated_at: string
}
