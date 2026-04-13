# Segprob

DINOv2-based image segmentation using spectral clustering and PDE-based label propagation.

![user interface](docs/assets/img1.png)

## Table of Contents

- [Overview](#overview)
- [How it works](#how-it-works)
- [Installation](#installation)
- [Usage](#usage)
- [Configuration reference](#configuration-reference)
- [API reference](#api-reference)
- [Development](#development)
- [Known limitations](#known-limitations)
- [Licensing notice](#model-licensing-notice)

---

## Overview

Segprob segments images into semantically meaningful regions without any labeled training data. It combines DINOv2's patch-level features with spectral clustering and a graph-based PDE solver to produce clean, boundary-respecting segmentation masks.

The tool works best on images where objects have distinct visual character like different texture, color, or structure. It handles complex natural scenes reasonably well but is not a replacement for supervised models on domain-specific tasks like medical imaging or satellite data.

---

## How It Works

The pipeline has four subsequent stages and each one is trying to solve a specific limitation of the previous.

### 1. Feature Extraction

Raw pixels are a poor basis for grouping because of color-wise pixels can be identical but semantically belong to different objects on sceen. To get past this, the image is passed through DINOv2 (ViT-B/14 with register tokens), which produces a 768-dimensional feature vector for each 14×14 pixel patch. These vectors encode semantic context: patches on the same object tend to be close in feature space even when their colors differ.

```
Image (H×W×3) → DINOv2 ViT → Patch tokens (H/14 × W/14 × 768)
```

All feature vectors are L2-normalized before the next stage, so that similarity is measured by angle (cosine) rather than magnitude.

### 2. Spectral Clustering

With features in hand, the goal is to group patches that belong together. Simple k-means in feature space would work for well-separated objects but struggles when clusters aren't convex or when you don't know how many objects are present.

Spectral clustering solves both problems. An affinity graph is built where each patch is a node and edge weights reflect cosine similarity - with a steep nonlinearity (`sim³`) applied to suppress weak connections and a hard threshold to disconnect patches that are clearly unrelated. The normalized graph Laplacian is then decomposed, and the eigengap heuristic picks K automatically by finding where the eigenvalue spectrum has the largest drop - an indicator of how many coherent groups exist.

K-means is then run in the low-dimensional eigenspace to produce initial patch-level labels. This is where the number of segments is determined.

### 3. Dirichlet PDE Refinement

Spectral clustering operates at patch resolution (one label per 14×14 block), so boundaries are coarse and blocky. The goal of this stage is to propagate those labels to individual pixels while respecting actual image edges.

Each spectral label is first eroded to find its reliable "core" - pixels far from any boundary that are almost certainly correctly labeled. These cores become fixed boundary conditions. A pixel-level affinity graph is then built using LAB color similarity, and a Dirichlet problem is solved: find the label probability field that matches the seed values at the cores and varies smoothly everywhere else, with low conductance across strong color edges. This is solved with conjugate gradient.

The result is a full-resolution probability map per class, with boundaries that follow color edges rather than patch grid lines. Guided filtering is applied afterward as an edge-aware smoother to clean up any remaining artifacts.

### 4. Post-processing

Three cleanup passes run after the PDE:

**Boundary smoothing** applies a mode filter to remove thin phantom boundaries and single-pixel label noise that slips through the PDE stage.

**Island absorption** finds connected components that are too small to be meaningful (configurable threshold) and reassigns them to their dominant neighbor. This handles fragments from texturally ambiguous regions.

**Semantic merging** looks at adjacent segment pairs and merges any two that are determined to belong to the same object. This is done in two stages. The first stage compares the average DINOv2 feature vectors of the two segments directly: if their cosine similarity is high enough, they are merged immediately. The second stage handles a harder class of over-segmentation where the direct similarity is lower than the merge threshold but the two fragments are still well-connected through the affinity graph. This occurs on objects with internally varied appearance, such as an animal where the face and flank produce genuinely different patch embeddings despite being the same object. For these cases, diffusion distance is used as a second opinion: it measures how well-connected two segments are through all intermediate patches rather than point-to-point, catching fragment pairs that the cosine stage misses.

---

## Installation

### Prerequisites

- **Python 3.13+** with `uv` package manager
- **Docker** and **Docker Compose**
- **NVIDIA Container Toolkit** (required for GPU acceleration)

### Local Development

```bash
# Install dependencies
uv sync

# Run example
python examples/main.py

# Run tests
pytest tests/
```

### Docker Web UI

```bash
# Build and start all services
docker-compose up --build

# Access the UI at http://localhost:8780
```

Services:
- **nginx** (port 8780): Reverse proxy and static file server
- **backend** (port 8000): FastAPI backend with GPU support
- **frontend**: Vue.js web application

Data (images, masks, databases) is stored in `./data`, bind-mounted into the container.

On first run, DINOv2 (~300MB) will be downloaded and cached in `~/.cache/torch`.

#### Building the Frontend

```bash
cd frontend
npm install
npm run build
```

---

## Usage

### Web UI

Open http://localhost:8780 in your browser.

1. **Create a project** and configure segmentation settings
2. **Upload images** by dragging them onto the project
3. **Segment** by clicking the Segment button on any image
4. **View results** using the view mode selector:

| Mode | Description |
|------|-------------|
| `original` | Raw input image |
| `mask` | Colored segmentation mask |
| `boundary` | Segment boundaries in red |
| `pca` | PCA of DINOv2 features (3 components → RGB), useful for diagnosing feature quality |
| `attention` | DINOv2 CLS attention heatmap |

5. **Edit** using the brush, pipette, or merge tools to fix segments manually
6. **Export** masks in your preferred format

The PCA view is worth checking before tuning. It shows you what the features look like before any clustering. If objects are clearly separated in PCA, bad segmentation is a clustering or refinement problem. If PCA also looks muddled, the features themselves are the issue (usually a resolution or preprocessing problem).

---

## Configuration Reference

All settings live in `SegmentationConfig` and available also via UI. Most users will only need to touch a handful of them. The sections below explain what each parameter does and how to use it to fix specific problems.

---

### Where to Start

If segmentation results using default settings aren't good, a reasonable diagnostic order is:

1. **Check the PCA view first.** If features look clean there, the problem is in clustering or post-processing. If PCA looks noisy or objects bleed together, check `dino_max_dim` - the image may be too small.

2. **Look at K.** The title bar shows `K=N`. If K is much higher than the number of distinct objects in the image, the eigengap heuristic is over-splitting. Tighten `wormhole_threshold` slightly (e.g. 0.5 - 0.65) to create stronger graph disconnections. If K is too low and objects are being collapsed together, lower it (e.g. 0.7).

3. **If the right objects are found but boundaries are ragged,** the PDE refinement is the culprit. Try increasing `pde_rgb_weight` to make color edges stronger, or increasing `gf_radius` for smoother boundaries.

4. **If small fragments appear everywhere,** lower `min_island_ratio` or reduce `merge_threshold` to allow more aggressive cleanup.

---

### Cluster Settings

| Parameter | Default | Description |
|-----------|---------|-------------|
| `min_objects` | 3 | Minimum number of segments (manual K mode only) |
| `max_objects` | 15 | Maximum number of segments (manual K mode only) |
| `auto_max_objects` | 30 | Upper bound when auto K is enabled |

`min_objects` and `max_objects` only apply when `auto_k` is false. In auto mode, K is chosen purely from the eigengap, bounded by `auto_max_objects`.

Setting `auto_max_objects` too high on simple scenes (e.g., a portrait with 3 objects) can cause the heuristic to find spurious gaps and over-segment. Capping it at 10-15 for simple scenes is sensible.

---

### DINOv2 Settings

| Parameter | Default | Description |
|-----------|---------|-------------|
| `use_dino` | true | Enable DINOv2 feature extraction |
| `dino_model` | `dinov2_vitb14_reg` | Model variant |
| `dino_max_dim` | 1920 | Maximum image dimension fed to DINO |
| `patch_size` | 14 | ViT patch size in pixels |

**`dino_max_dim`** is one of the most impactful settings. Larger values preserve finer spatial detail in the features (important for images with small objects or fine textures), at the cost of more memory and compute. If small objects are getting ignored or merging into background, try raising this to 2560. If you're running on limited VRAM, 1280 is a reasonable lower bound before quality degrades noticeably.

**`dino_model`**: `dinov2_vitb14_reg` (base with register tokens) is the default and works well generally. Register tokens reduce patch-level feature noise, especially in uniform background regions. If you have the VRAM budget, `dinov2_vitl14_reg` (large) produces noticeably better features on complex scenes.

---

### Clustering Algorithm

| Parameter | Default | Description |
|-----------|---------|-------------|
| `wormhole_threshold` | 0.65 | Remove affinity graph edges below this cosine similarity |
| `auto_k` | true | Automatically select K via eigengap heuristic |
| `eigengap_stability_threshold` | 0.45 | Minimum cluster separation score to accept K |

**`wormhole_threshold`** controls how aggressively the affinity graph is pruned before spectral clustering. It has the biggest effect on K and on whether parts of the same object end up in separate clusters.

- **Too high (e.g. 0.75+):** only very similar patches stay connected. Large objects with internal texture variation (trees, people, cars) get split into parts because within-object edges are pruned. K will be inflated.
- **Too low (e.g. 0.55-):** too many cross-object edges survive. Spectrally distinct objects get merged into the same cluster. K will be deflated, and boundaries become vague.
- **0.65** works for most scenes with minimal post-processing required. For images with many visually similar but semantically distinct regions (e.g. multiple cars of similar color), try nudging up to 0.68–0.70.

**`eigengap_stability_threshold`** controls how aggressively K is reduced when cluster quality is poor. After the eigengap heuristic picks an initial K, a stability check measures how well-separated the resulting clusters are. If the separation score is below this threshold, K is stepped down until clusters become sufficiently distinct.

- **Lower values (0.3-0.4):** Allow more segments with weaker separation. Use when objects are being over-merged.
- **Higher values (0.5-0.6):** Require stronger separation, merging similar regions. Use when K is inflated by noise.
- **0.45** is a balanced default that works for most scenes.

---

### PDE Refinement

| Parameter | Default | Description |
|-----------|---------|-------------|
| `pde_max_dim` | 1024 | Image is downscaled to this for the PDE solve |
| `pde_rgb_weight` | 40.0 | Penalty for label flow across color edges |
| `pde_sem_weight` | 20.0 | Penalty for label flow across feature edges |
| `pde_edge_spike_threshold` | 2.0 | Relative edge sharpness above which a hard boundary wall is imposed |
| `pde_wall_weight` | 5.0 | Strength of the boundary wall penalty |

**`pde_rgb_weight`** is the primary boundary sharpness control. Higher values make the label field respect color edges more strictly - useful for images with crisp object boundaries (manufactured objects, high-contrast scenes). Lower values allow more label bleeding across soft boundaries - better for natural scenes with gradual transitions.

**`pde_sem_weight`** works alongside `pde_rgb_weight` but uses the DINOv2 features rather than raw color. Raising it helps when two regions are similar in color but distinct in texture or semantic content (e.g. pavement vs. grass of similar tone).

**`pde_edge_spike_threshold` / `pde_wall_weight`**: These control the "shadow bleed" protection - an adaptive wall that's applied at pixels where the local gradient is significantly sharper than surrounding gradients. At the default threshold of 2.0, a pixel must be at least 2× sharper than its 15-pixel neighborhood to trigger a wall. Lowering the threshold to 1.5 makes walls trigger more readily on softer edges; raising it to 3.0+ restricts walls to only very hard boundaries. `pde_wall_weight` controls how impermeable those walls are - 5.0 is a strong but not absolute barrier.

**`pde_max_dim`**: The PDE is solved at a downscaled resolution for performance. 1024 is a good balance. If boundaries look poorly placed on high-resolution images, try 1280 or 1536 - this sometimes matters more than any weight tuning. But beware this has a significant impact both on compute time and VRAM consumption.

---

### Post-processing

| Parameter | Default | Description |
|-----------|---------|-------------|
| `absorb_isolated_islands` | true | Merge small isolated regions into neighbors |
| `min_island_ratio` | 0.005 | Minimum region size as fraction of total image pixels |
| `boundary_smoothness` | 3 | Mode filter kernel size for boundary cleanup |
| `use_guided_filtering` | true | Apply guided filter after PDE |
| `gf_radius` | 15 | Guided filter spatial radius |
| `gf_eps` | 1e-4 | Guided filter edge sensitivity |
| `merge_threshold` | 0.90 | Merge adjacent segments with cosine similarity above this |
| `merge_use_diffusion` | true | Enable diffusion distance as a second merge stage |
| `merge_diffusion_cosine_floor` | 0.55 | Minimum cosine similarity for a pair to be considered by diffusion |
| `merge_diffusion_threshold` | 0.30 | Maximum diffusion distance to trigger a merge |
| `merge_diffusion_t` | 2 | Diffusion time steps |
| `merge_diffusion_eig_floor` | 0.01 | Minimum relative eigenvalue to include in diffusion computation |

**`min_island_ratio`**: a value of 0.005 means any connected component smaller than 0.5% of the image is absorbed. For a 1000×800 image, that's ~4000 pixels. If many small valid objects are being swallowed (e.g. a scene with distant cars or signage), lower this to 0.002. If fragment noise persists, raise to 0.01.

**`merge_threshold`**: controls when two adjacent segments are considered the same object and merged by the first (cosine) stage. At 0.90, only nearly identical feature centroids trigger a merge - this is a conservative value. Lowering to 0.7-0.85 is useful when large objects (people, animals) are consistently split into 2-3 parts, but watch for unintended merges in scenes with texturally similar but distinct objects. Raising above 0.92 effectively disables the cosine stage.

**`merge_use_diffusion`**: master switch for the diffusion distance merge stage. When disabled, the merge step falls back to cosine similarity only. Useful for A/B testing whether the diffusion stage is helping or hurting on a given image class.

**`merge_diffusion_cosine_floor`**: pairs with cosine similarity below this value are not considered by the diffusion stage at all, regardless of their diffusion distance. This is a safety rail that prevents merging segments whose features are too dissimilar to be plausibly the same object. The default of 0.55 sits just below the observed intra-object similarity range for challenging cases like animals with varied coat patterns. Raise this if the diffusion stage is producing unexpected merges; lower it if cases you want to catch are still being skipped.

**`merge_diffusion_threshold`**: the maximum diffusion distance at which two segments are merged by the diffusion stage. Lower values are more conservative and produce fewer merges; higher values are more aggressive. The right value depends on the eigenvalue scale of your specific images, so it is worth enabling DEBUG logging and checking the logged diffusion distances for known correct and incorrect pairs before committing to a number. The default of 0.30 is a reasonable starting point.

**`merge_diffusion_t`**: the number of steps the diffusion walks through the affinity graph. At t=1, only direct patch-to-patch connections matter. At t=2 or t=3, indirect connections through intermediate patches are also captured, which is what allows the diffusion stage to merge fragments of the same object even when their direct similarity is low. Values above 4 risk over-merging because enough hops connect almost anything. The useful range for most images is 1 to 3.

**`merge_diffusion_eig_floor`**: eigenvectors whose eigenvalue is below this fraction of the maximum eigenvalue are excluded from the diffusion computation. These low-eigenvalue components correspond to noise in the affinity matrix rather than coherent structure. The default of 0.01 (1% of max) works well in practice. Lower this to 0.005 if diffusion distances seem erratic; raise to 0.05 on heavily textured images where noise eigenvectors are more prevalent.

**`gf_radius` / `gf_eps`**: the guided filter uses the grayscale image as a guide to sharpen probability map boundaries. Larger `gf_radius` produces smoother boundaries but may over-smooth fine structure. Smaller `gf_eps` makes the filter respond more strongly to edges; larger `gf_eps` makes it behave more like a plain blur. The defaults work well; the main reason to touch these is if boundaries look overly jaggy (`gf_radius` up) or if fine object outlines are being rounded off (`gf_radius` down, `gf_eps` up).

**`boundary_smoothness`**: kernel size for the mode filter applied after PDE. Higher values (5-7) produce smoother boundaries but may blur fine details. Odd numbers only. Default of 3 is minimal smoothing.

---

### Boundary Refinement

Wavefront boundary refinement is an optional post-processing stage that can improve boundaries on complex shapes. It's disabled by default.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `refine_boundaries` | false | Enable wavefront boundary refinement |
| `wave_max_iters` | 20 | Maximum iterations for wavefront contraction |
| `wave_entry_threshold` | 2.0 | Lab distance threshold for releasing boundary pixels |
| `wave_min_core_pixels` | 50 | Minimum pixels for a valid core region |
| `wave_min_segment_pixels` | 100 | Minimum segment size to refine |
| `wave_erosion_radius` | 8 | Erosion kernel radius for core extraction |
| `wave_compactness_threshold` | 0.08 | Minimum compactness (4πA/P²) to trigger refinement |
| `wave_sdf_smooth_radius` | 60 | Signed distance field smoothing kernel |
| `wave_elastic_alpha` | 0.6 | Blend between original and smoothed geometry |
| `wave_edge_protection` | 8.0 | Gradient-based edge protection multiplier |

**When to enable:** The wavefront refinement is most useful for images with objects that have irregular, non-convex boundaries (animals, complex machinery, people in poses). It can clean up jagged boundaries that the PDE stage couldn't resolve.

**How it works:** Each segment is eroded to find its "core" - pixels safely far from boundaries. The boundary is then iteratively contracted, releasing pixels that are sufficiently different from the core's color distribution. Finally, signed distance field smoothing regularizes the boundary shape while respecting strong edges.

**`wave_compactness_threshold`**: Complex shapes with low compactness (long perimeters relative to area) are skipped by default. This protects objects with intricate coastlines (statues, trees) from having their detail smoothed away. Lower this threshold to refine more shapes.

**`wave_elastic_alpha`**: Controls the blend between original geometry and SDF-smoothed geometry. 0.0 preserves the original exactly; 1.0 fully smooths. The default of 0.6 keeps 60% smoothing while anchoring to the original shape.

---

### Hardware

| Parameter | Default | Description |
|-----------|---------|-------------|
| `device` | `cuda` | Compute device (`cuda` or `cpu`) |

CPU inference works but is significantly slower - expect at least 5–10× longer runtimes on high-resolution images. If CUDA is unavailable, the segmenter falls back to CPU automatically regardless of this setting.

---

## API Reference

### REST API

#### Projects

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/projects` | Create a new project |
| GET | `/api/v1/projects` | List all projects |
| GET | `/api/v1/projects/{project_id}` | Get project details |
| PATCH | `/api/v1/projects/{project_id}` | Update project |
| DELETE | `/api/v1/projects/{project_id}` | Delete project |

#### Images

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/projects/{project_id}/images` | Upload an image |
| GET | `/api/v1/projects/{project_id}/images` | List project images |
| GET | `/api/v1/images/{image_id}` | Get image details |
| PATCH | `/api/v1/images/{image_id}` | Update image settings |
| DELETE | `/api/v1/images/{image_id}` | Delete image |
| GET | `/api/v1/images/{image_id}/result` | Get segmentation result |
| GET | `/api/v1/images/{image_id}/mask-raw` | Get raw mask for editing |
| POST | `/api/v1/images/{image_id}/mask` | Save edited mask |

#### Results

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/v1/results/{path}` | Serve result files (masks, boundaries, analyses) |

### WebSocket API

#### Segmentation

**Endpoint**: `ws://localhost:8000/api/v1/ws/segment/{image_id}`

```json
// Client → Server
{ "action": "segment" }

// Server → Client
{ "type": "start", "image_id": "..." }
{ "type": "complete", "image_id": "...", "duration_seconds": 5.2, "num_segments": 8 }
{ "type": "error", "image_id": "...", "error_message": "..." }
```

#### Analysis (PCA + Attention)

**Endpoint**: `ws://localhost:8000/api/v1/ws/analyze/{image_id}`

```json
// Client → Server
{ "action": "analyze" }

// Server → Client
{ "type": "analyze_start", "image_id": "..." }
{ "type": "analyze_complete", "image_id": "...", "pca_path": "analyses/.../pca.png", "attention_path": "analyses/.../attention.png", "duration_seconds": 3.1 }
{ "type": "analyze_error", "image_id": "...", "error_message": "..." }
```

---

## Development

### Running Tests

```bash
# All tests
pytest tests/

# Specific file
pytest backend/tests/test_dino_attention.py -v

# With coverage
pytest --cov=segprob tests/
```

### Linting

```bash
ruff check .
ruff format .
```

### Frontend Development

```bash
cd frontend
npm install
npm run dev      # dev server
npm run build    # production build
npm run test
```

### Docker

```bash
docker-compose up -d --build          # rebuild and start
docker-compose logs -f backend        # backend logs
docker-compose logs -f frontend       # frontend logs
```

### Project Structure

```
segprob/
├── src/segprob/           # Core segmentation library
│   ├── config.py          # SegmentationConfig
│   ├── dino.py            # DINOv2 extraction
│   ├── features.py        # Feature extractor
│   ├── segmenter.py       # Main segmenter
│   ├── spectral.py        # Spectral clustering
│   └── visualization.py   # Visualization utils
├── backend/               # FastAPI backend
│   ├── app/
│   │   ├── api/           # API routes
│   │   ├── models/        # Pydantic models
│   │   └── services/      # Business logic
│   └── tests/
├── frontend/              # Vue.js frontend
│   └── src/
│       ├── api/
│       ├── components/
│       ├── stores/
│       └── types/
├── data/                  # Project data (bind-mounted)
└── docker-compose.yml
```

## Known Limitations

### Texturally similar but semantically distinct regions

DINOv2 features encode visual appearance, not semantic identity. Two objects that look similar - same-colored cars, a concrete wall next to a concrete road, bark next to dark soil - will have similar feature vectors and tend to merge into one segment. No amount of threshold tuning fully recovers this, because the signal the pipeline relies on simply isn't there at the feature level.

### Repetitive patterns and fine structure

Scenes dominated by repetitive texture (tiled floors, gravel, dense foliage, crowds) confuse the eigengap heuristic. The affinity graph ends up with many small, weakly separated clusters rather than a few strong ones, and K is often inflated significantly. Manual K bounds (`min_objects` / `max_objects`) help here more than auto mode.

### Large uniform objects

Very large objects with internally consistent appearance (open sky, a plain wall, a road surface) sometimes get split across multiple segments when a slight lighting gradient or compression artifact creates just enough feature variation for spectral clustering to find a cut. The `merge_threshold` parameter is the right lever for straightforward cases. For objects where the feature variation is higher -- a large animal, a person in patterned clothing -- `merge_threshold` alone is often not enough because the cosine similarity between fragments sits well below the safe threshold range. Enabling `merge_use_diffusion` is the more effective approach in those cases: the diffusion stage can recover fragments that are well-connected through intermediate patches even when their direct feature similarity is low.

### Over-segmentation

The dominant failure mode on natural scene images is over-segmentation: one real-world object is split into two or more segments because spectral clustering found genuine feature variation within it. Objects with internally varied appearance -- animals, people, objects with complex surface texture -- are particularly prone to this. The cosine-based merge step alone cannot recover these cases reliably because intra-object cosine similarity can be as low as 0.55-0.70, far below a safe merge threshold.

Enabling `merge_use_diffusion` is the most effective mitigation currently available. The diffusion stage consults the full affinity graph structure rather than direct pairwise similarity, and can identify fragments that are well-connected through shared intermediate regions even when they are not directly similar. Tune `merge_diffusion_cosine_floor` and `merge_diffusion_threshold` based on the debug-logged distance values for your specific image class before committing to defaults.

### Small objects

Objects that span only a few DINO patches (anything smaller than roughly 50–80px at the input resolution) are poorly represented in the feature grid and frequently get absorbed into neighboring segments during post-processing. Raising `dino_max_dim` helps up to a point, but there is a hard floor set by the 14px patch size.

### K Auto-Detection is a heuristic

The eigengap heuristic works well on scenes with a small number of visually distinct objects and degrades as scene complexity increases. It has no concept of semantic plausibility - it cannot distinguish between a scene that genuinely has 12 objects and a noisy scene where the affinity matrix produces 12 weak clusters. If auto K consistently gives wrong results on your images, switching to manual bounds and using the PCA view to sanity-check feature quality is more productive than tuning `wormhole_threshold` in isolation.

### Computational cost scales with resolution

The PDE refinement and spectral decomposition are the expensive steps. The PDE is solved at `pde_max_dim` resolution - going above 1280 on high-res images will noticeably increase solve time. The eigendecomposition cost grows with the number of patches, so very high `dino_max_dim` values on large images can become slow even on GPU.

### Crowded scenes

DINOv2 may struggle to distinguish individual objects in crowded scenes which untimately leads to either fractured or merged segmentation mask. Possibly the best approach in such scenario is to manually edit mask with provided tools.

### Not a substitute for supervised models on specific domains

Segprob is a general-purpose tool. On domains where labeled data exists and consistent performance is required - medical imaging, satellite imagery, industrial inspection, a fine-tuned supervised model will outperform it reliably. This tool is most useful when labeled data is unavailable, the domain is general, or you need a fast exploratory look at what's in an image.


## Model Licensing Notice

This project dynamically downloads pretrained DINOv2 weights at runtime.
These weights are licensed under CC-BY-NC 4.0 (non-commercial).

For results illustration the README.md file uses Pascal VOC that is released under the Creative Commons Attribution 2.5 License. Users are free to share, adapt, and use the dataset, provided appropriate credit is given. 

⚠️ Important:
- The repository itself is MIT licensed.
- However, using DINOv2 weights restricts usage to NON-COMMERCIAL purposes.

If you intend to use this project commercially:
- Do not use DINOv2 weights.
- Replace them with a permissive alternative.