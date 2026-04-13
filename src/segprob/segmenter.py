import logging
import cv2
import torch
import torch.nn.functional as F
import numpy as np
from torch import Tensor
from segprob.config import SegmentationConfig
from segprob.features import FeatureExtractor
from segprob.spectral import SpectralClusterer

logger = logging.getLogger(__name__)
Metric = dict[str, int | float]


class ProbabilisticSegmenter:
    def __init__(self, config: SegmentationConfig) -> None:
        self.config = config
        self.extractor = FeatureExtractor(config)
        self.clusterer = SpectralClusterer(config)
        self.device = torch.device(
            config.device if torch.cuda.is_available() else "cpu"
        )

    def segment(self, image: np.ndarray) -> tuple[np.ndarray, list[Metric]]:
        patches = self.extractor.extract(image)
        patch_labels, dynamic_K, eigenvectors, eigenvalues = self.clusterer.cluster(patches)

        logger.debug(
            "spectral clustering: dynamic_K=%s, patch_labels unique=%s",
            dynamic_K,
            torch.unique(patch_labels).tolist(),
        )

        original_h, original_w = image.shape[:2]

        patch_labels_t = patch_labels.unsqueeze(0).unsqueeze(0).float()
        blocky_label_map_t = (
            F.interpolate(patch_labels_t, size=(original_h, original_w), mode="nearest")
            .squeeze(0)
            .squeeze(0)
        )

        logger.debug(
            "after upscale: blocky_label_map unique=%s",
            torch.unique(blocky_label_map_t).tolist(),
        )

        markers_t = self._extract_safe_cores_torch(blocky_label_map_t)

        logger.debug(
            "after safe cores: markers unique=%s", torch.unique(markers_t).tolist()
        )

        label_map_t = self._dirichlet_graph_optimization_torch(
            image, markers_t, patches
        )

        logger.debug(
            "after PDE: label_map unique=%s", torch.unique(label_map_t).tolist()
        )

        # 1. Smooth boundaries first: removes phantom boundary noise before
        # wavefront contraction reads the label map topology.
        label_map_t = self._smooth_boundaries(label_map_t)

        logger.debug(
            "after smooth: label_map unique=%s", torch.unique(label_map_t).tolist()
        )

        # 2. Wavefront boundary contraction
        if getattr(self.config, "refine_boundaries", False):
            logger.debug(
                "refine_boundaries=True, wavefront params: max_iters=%s, entry_threshold=%s",
                getattr(self.config, "wave_max_iters", 20),
                getattr(self.config, "wave_entry_threshold", 2.0),
            )
            label_map_np_pre = label_map_t.cpu().numpy().astype(np.int32)
            label_map_np_pre = self._refine_boundaries_wavefront(
                label_map_np_pre, image
            )
            label_map_t = torch.from_numpy(label_map_np_pre).to(self.device)

        # 3. Absorb isolated islands produced by contraction or PDE.
        if getattr(self.config, "absorb_isolated_islands", True):
            label_map_t = self._absorb_isolated_segments(label_map_t)

        logger.debug(
            "after absorb: label_map unique=%s", torch.unique(label_map_t).tolist()
        )

        # 4. Final global semantic merge.
        label_map_t = self._merge_semantic_regions_globally_torch(
            label_map_t, patches, eigenvectors, eigenvalues
        )

        logger.debug(
            "after merge: label_map unique=%s", torch.unique(label_map_t).tolist()
        )

        label_map_np = label_map_t.cpu().numpy().astype(np.int32)
        metrics = self._extract_metrics(label_map_np, patches, image)
        return label_map_np, metrics

    def _refine_boundaries_wavefront(
        self,
        label_map: np.ndarray,
        image: np.ndarray,
    ) -> np.ndarray:
        """
        Wavefront boundary contraction
        """
        max_iters = getattr(self.config, "wave_max_iters", 20)
        entry_threshold = getattr(self.config, "wave_entry_threshold", 2.0)
        min_core_pixels = getattr(self.config, "wave_min_core_pixels", 50)
        min_segment_pixels = getattr(self.config, "wave_min_segment_pixels", 100)
        erosion_radius = getattr(self.config, "wave_erosion_radius", 8)
        compactness_threshold = getattr(self.config, "wave_compactness_threshold", 0.08)
        sdf_radius = getattr(self.config, "wave_sdf_smooth_radius", 60)
        sdf_radius = (sdf_radius // 2) * 2 + 1
        elastic_alpha = getattr(self.config, "wave_elastic_alpha", 0.6)
        edge_protection = getattr(self.config, "wave_edge_protection", 8.0)

        h, w = label_map.shape

        smoothed_img = cv2.bilateralFilter(image, d=5, sigmaColor=25, sigmaSpace=25)
        img_lab = cv2.cvtColor(smoothed_img, cv2.COLOR_BGR2Lab).astype(np.float32)
        img_lab[..., 0] /= 100.0
        img_lab[..., 1] = (img_lab[..., 1] + 127.0) / 254.0
        img_lab[..., 2] = (img_lab[..., 2] + 127.0) / 254.0

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(grad_x**2 + grad_y**2)
        grad_mag /= grad_mag.max() + 1e-6

        unique_labels = np.unique(label_map)
        refined_map = label_map.copy()

        se3 = np.ones((3, 3), np.uint8)
        core_se = np.ones((erosion_radius * 2 + 1, erosion_radius * 2 + 1), np.uint8)

        for k in unique_labels:
            original_seg_mask = (label_map == k).astype(np.uint8)

            if int(original_seg_mask.sum()) < min_segment_pixels:
                continue

            # 1. Shape analysis: coastline-immune compactness gate
            contours, _ = cv2.findContours(
                original_seg_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
            )
            if not contours:
                continue

            # Apply approximate PolyDP to straighten the pixel staircases before measuring.
            # This yields the true geometric perimeter.
            approx_contours = [cv2.approxPolyDP(c, 1.5, True) for c in contours]

            area = original_seg_mask.sum()
            perimeter = sum([cv2.arcLength(c, True) for c in approx_contours])
            compactness = (4 * np.pi * area) / (perimeter * perimeter + 1e-6)

            if compactness < compactness_threshold:
                continue

            # 2. Dynamic core extraction
            core_mask = cv2.erode(original_seg_mask, core_se, iterations=1)
            if (
                int(core_mask.sum()) < min_core_pixels
                or int(core_mask.sum()) < 0.1 * area
            ):
                core_mask = cv2.erode(original_seg_mask, se3, iterations=1)

            if int(core_mask.sum()) < min_core_pixels:
                continue

            # 3. Gaussian mixture palette
            core_pixels = img_lab[core_mask == 1]
            if len(core_pixels) > 1500:
                core_pixels = core_pixels[
                    np.random.choice(len(core_pixels), 1500, replace=False)
                ]

            K_clusters = min(4, max(1, len(core_pixels) // 100))
            if K_clusters == 1:
                centers = core_pixels.mean(axis=0, keepdims=True)
                stds = np.maximum(core_pixels.std(axis=0, keepdims=True), 1e-4)
            else:
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
                _, labels, centers = cv2.kmeans(
                    core_pixels, K_clusters, None, criteria, 3, cv2.KMEANS_PP_CENTERS
                )
                stds = np.zeros_like(centers)
                for i in range(K_clusters):
                    pts = core_pixels[labels.flatten() == i]
                    stds[i] = (
                        np.maximum(pts.std(axis=0), 1e-4)
                        if len(pts) > 1
                        else np.array([1e-4] * 3)
                    )

            # 4. Active contour wavefront
            for _iteration in range(max_iters):
                current_mask = (refined_map == k).astype(np.uint8)
                if int(current_mask.sum()) == 0:
                    break

                eroded = cv2.erode(current_mask, se3, iterations=1)
                boundary = current_mask - eroded

                boundary_ys, boundary_xs = np.where(boundary == 1)
                if len(boundary_ys) == 0:
                    break

                boundary_lab = img_lab[boundary_ys, boundary_xs]
                b_grad = grad_mag[boundary_ys, boundary_xs]

                min_dists = np.full(len(boundary_ys), np.inf)
                for i in range(K_clusters):
                    diff = (boundary_lab - centers[i]) / stds[i]
                    dist = np.sqrt((diff**2).sum(axis=1))
                    min_dists = np.minimum(min_dists, dist)

                dynamic_thresholds = entry_threshold + (edge_protection * b_grad)

                release_mask = min_dists > dynamic_thresholds
                release_ys = boundary_ys[release_mask]
                release_xs = boundary_xs[release_mask]

                if len(release_ys) == 0:
                    break

                release_coords = list(zip(release_ys, release_xs))
                np.random.shuffle(release_coords)

                for ry, rx in release_coords:
                    y0, y1 = max(0, ry - 1), min(h, ry + 2)
                    x0, x1 = max(0, rx - 1), min(w, rx + 2)
                    nbhood = refined_map[y0:y1, x0:x1].flatten()
                    others = nbhood[nbhood != k]

                    if len(others) > 0:
                        vals, counts = np.unique(others, return_counts=True)
                        refined_map[ry, rx] = vals[np.argmax(counts)]

            # 5. Elastic level set smoothing (Signed Distance Field Flow)
            final_mask = (refined_map == k).astype(np.uint8)

            # dist_in: Positive distances inside the object
            # dist_out: Positive distances outside the object
            dist_in = cv2.distanceTransform(final_mask, cv2.DIST_L2, 5)
            dist_out = cv2.distanceTransform(1 - final_mask, cv2.DIST_L2, 5)

            # SDF: 0 at boundary, positive inside, negative outside
            sdf = dist_in - dist_out

            # Curvature flow: smooth the continuous distance gradient
            smoothed_sdf = cv2.GaussianBlur(sdf, (sdf_radius, sdf_radius), 0)

            # Elastic anchoring: blend the smoothed field with the original.
            # "approximate between past and present geometry"
            blended_sdf = (1.0 - elastic_alpha) * sdf + elastic_alpha * smoothed_sdf

            # Extract the new sub-pixel zero-crossing as the final discrete mask
            smoothed_mask = (blended_sdf > 0).astype(np.uint8)

            # Reconciliation via Stochastic Voronoi Fill
            gained = (smoothed_mask == 1) & (final_mask == 0)
            refined_map[gained] = k

            lost = (smoothed_mask == 0) & (final_mask == 1)
            lost_ys, lost_xs = np.where(lost)
            lost_coords = list(zip(lost_ys, lost_xs))
            np.random.shuffle(lost_coords)

            for ry, rx in lost_coords:
                y0, y1 = max(0, ry - 1), min(h, ry + 2)
                x0, x1 = max(0, rx - 1), min(w, rx + 2)
                nbhood = refined_map[y0:y1, x0:x1].flatten()
                others = nbhood[nbhood != k]

                if len(others) > 0:
                    vals, counts = np.unique(others, return_counts=True)
                    refined_map[ry, rx] = vals[np.argmax(counts)]

        return refined_map.astype(np.int32)

    def _extract_safe_cores_torch(self, label_map: Tensor) -> Tensor:
        K_max = int(label_map.max().item()) + 1

        patch_size = getattr(self.config, "patch_size", 14)
        k_size = max(3, int(patch_size * 0.8))
        if k_size % 2 == 0:
            k_size += 1
        pad = k_size // 2

        one_hot = (
            F.one_hot(label_map.long(), num_classes=K_max)
            .permute(2, 0, 1)
            .float()
            .unsqueeze(0)
        )
        eroded = 1.0 - F.max_pool2d(
            1.0 - one_hot, kernel_size=k_size, stride=1, padding=pad
        )
        eroded = eroded.squeeze(0)

        valid_classes = eroded.amax(dim=(1, 2)) > 0

        logger.debug(
            "K_max=%s, k_size=%s, valid_classes=%s, num_valid=%s",
            K_max,
            k_size,
            valid_classes.tolist(),
            valid_classes.sum().item(),
        )

        class_idx = torch.arange(
            1, K_max + 1, dtype=torch.int32, device=self.device
        ).view(K_max, 1, 1)
        class_idx = class_idx * valid_classes.view(K_max, 1, 1)

        markers = (eroded * class_idx).max(dim=0)[0].int()
        logger.debug(
            "markers unique=%s, num_nonzero=%s",
            torch.unique(markers).tolist(),
            (markers > 0).sum().item(),
        )
        return markers

    def _guided_filter_torch(
        self, I: Tensor, p: Tensor, radius: int, eps: float
    ) -> Tensor:
        ksize = 2 * radius + 1
        pad = radius

        def box_filter(x):
            return F.avg_pool2d(
                x, kernel_size=ksize, stride=1, padding=pad, count_include_pad=False
            )

        mean_I = box_filter(I)
        mean_p = box_filter(p)
        mean_Ip = box_filter(I * p)
        cov_Ip = mean_Ip - mean_I * mean_p
        mean_II = box_filter(I * I)
        var_I = mean_II - mean_I * mean_I
        a = cov_Ip / (var_I + eps)
        b = mean_p - a * mean_I
        return box_filter(a) * I + box_filter(b)

    def _batched_cg(
        self, A_func, b: Tensor, max_iter: int = 1000, rtol: float = 1e-4
    ) -> Tensor:
        x = torch.zeros_like(b)
        r = b - A_func(x)
        p = r.clone()
        rsold = torch.sum(r * r, dim=0)
        b_norm = torch.sqrt(torch.sum(b * b, dim=0))
        active_mask = rsold > 0

        for _ in range(max_iter):
            if not active_mask.any():
                break
            Ap = A_func(p)
            alpha = torch.zeros_like(rsold)
            denom = torch.sum(p * Ap, dim=0)
            valid = active_mask & (denom > 1e-12)
            alpha[valid] = rsold[valid] / denom[valid]
            x = x + alpha * p
            r = r - alpha * Ap
            rsnew = torch.sum(r * r, dim=0)
            active_mask = torch.sqrt(rsnew) > (rtol * b_norm)
            if not active_mask.any():
                break
            beta = torch.zeros_like(rsold)
            beta[active_mask] = rsnew[active_mask] / (rsold[active_mask] + 1e-12)
            p = r + beta * p
            rsold = rsnew

        return x

    def _dirichlet_graph_optimization_torch(
        self, image: np.ndarray, markers_t: Tensor, patches: Tensor
    ) -> Tensor:
        original_h, original_w = image.shape[:2]

        max_dim = getattr(self.config, "pde_max_dim", 1024)
        scale = min(max_dim / original_h, max_dim / original_w)
        new_h, new_w = int(original_h * scale), int(original_w * scale)

        img_small = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        markers_small_t = (
            F.interpolate(
                markers_t.unsqueeze(0).unsqueeze(0).float(),
                size=(new_h, new_w),
                mode="nearest",
            )
            .squeeze(0)
            .squeeze(0)
            .long()
        )

        patches_t = patches.permute(2, 0, 1).unsqueeze(0).float()
        patches_small_t = (
            F.interpolate(patches_t, size=(new_h, new_w), mode="nearest")
            .squeeze(0)
            .permute(1, 2, 0)
        )
        patches_small_t = F.normalize(patches_small_t, p=2, dim=-1)

        N = new_h * new_w

        img_lab = cv2.cvtColor(img_small, cv2.COLOR_BGR2Lab).astype(np.float32)
        img_lab[..., 0] /= 100.0
        img_lab[..., 1] = (img_lab[..., 1] + 127.0) / 254.0
        img_lab[..., 2] = (img_lab[..., 2] + 127.0) / 254.0
        lab_t = torch.from_numpy(img_lab).to(self.device)

        pde_rgb_wt = getattr(self.config, "pde_rgb_weight", 40.0)
        pde_color_wt = getattr(self.config, "pde_color_weight", 20.0)
        sem_floor = getattr(self.config, "pde_sem_floor", 0.01)

        diff_x_lab_sq = torch.sum((lab_t[:, :-1] - lab_t[:, 1:]) ** 2, dim=-1)
        diff_x_sem_sq = torch.sum(
            (patches_small_t[:, :-1] - patches_small_t[:, 1:]) ** 2, dim=-1
        )
        diff_y_lab_sq = torch.sum((lab_t[:-1, :] - lab_t[1:, :]) ** 2, dim=-1)
        diff_y_sem_sq = torch.sum(
            (patches_small_t[:-1, :] - patches_small_t[1:, :]) ** 2, dim=-1
        )

        w_x = torch.exp(
            -pde_rgb_wt * diff_x_lab_sq * (diff_x_sem_sq + sem_floor)
        ) * torch.exp(-pde_color_wt * diff_x_lab_sq)
        w_y = torch.exp(
            -pde_rgb_wt * diff_y_lab_sq * (diff_y_sem_sq + sem_floor)
        ) * torch.exp(-pde_color_wt * diff_y_lab_sq)

        idx_grid = torch.arange(N, device=self.device).view(new_h, new_w)
        idx1_x, idx2_x = idx_grid[:, :-1].flatten(), idx_grid[:, 1:].flatten()
        idx1_y, idx2_y = idx_grid[:-1, :].flatten(), idx_grid[1:, :].flatten()

        i_idx = torch.cat([idx1_x, idx2_x, idx1_y, idx2_y])
        j_idx = torch.cat([idx2_x, idx1_x, idx2_y, idx1_y])
        weights = torch.cat(
            [w_x.flatten(), w_x.flatten(), w_y.flatten(), w_y.flatten()]
        )

        W = torch.sparse_coo_tensor(
            torch.stack([i_idx, j_idx]), weights, (N, N), device=self.device
        ).coalesce()
        D_vec = torch.sparse.mm(W, torch.ones((N, 1), device=self.device)).squeeze(1)

        markers_flat = markers_small_t.flatten()
        known_mask = markers_flat > 0
        unknown_mask = markers_flat == 0

        U_idx = torch.nonzero(unknown_mask).squeeze(1)
        M_idx = torch.nonzero(known_mask).squeeze(1)

        if len(M_idx) == 0:
            return torch.zeros(
                (original_h, original_w), dtype=torch.int32, device=self.device
            )

        unique_classes = torch.unique(markers_flat[known_mask])
        K = len(unique_classes)

        class_map = torch.zeros(
            int(unique_classes.max().item()) + 1, dtype=torch.long, device=self.device
        )
        class_map[unique_classes] = torch.arange(K, device=self.device)

        M_mapped = class_map[markers_flat[known_mask]]
        M_one_hot = F.one_hot(M_mapped, num_classes=K).float()

        def apply_L_UU(x_U: Tensor) -> Tensor:
            x_full = torch.zeros((N, K), dtype=torch.float32, device=self.device)
            x_full[U_idx] = x_U
            Wx = torch.sparse.mm(W, x_full)
            return (D_vec.unsqueeze(1) * x_full - Wx)[U_idx]

        x_full_M = torch.zeros((N, K), dtype=torch.float32, device=self.device)
        x_full_M[M_idx] = M_one_hot
        Wx_M = torch.sparse.mm(W, x_full_M)
        B = -(D_vec.unsqueeze(1) * x_full_M - Wx_M)[U_idx]

        x_U = torch.clamp(
            self._batched_cg(apply_L_UU, B, max_iter=200, rtol=1e-4), 0.0, 1.0
        )

        probabilities = torch.zeros((N, K), dtype=torch.float32, device=self.device)
        probabilities[U_idx] = x_U
        probabilities[M_idx] = M_one_hot

        prob_volume = probabilities.view(new_h, new_w, K).permute(2, 0, 1).unsqueeze(0)
        prob_hr = F.interpolate(
            prob_volume,
            size=(original_h, original_w),
            mode="bicubic",
            align_corners=False,
        )

        if getattr(self.config, "use_guided_filtering", True):
            guidance_t = (
                torch.from_numpy(
                    cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
                )
                .to(self.device)
                .unsqueeze(0)
                .unsqueeze(0)
            )
            gf_r = getattr(self.config, "gf_radius", 15)
            gf_eps = getattr(self.config, "gf_eps", 1e-3)
            prob_hr = self._guided_filter_torch(guidance_t, prob_hr, gf_r, gf_eps)

        final_idx = torch.argmax(prob_hr.squeeze(0), dim=0)

        final_map = torch.zeros(
            (original_h, original_w), dtype=torch.int32, device=self.device
        )
        for idx_c, k in enumerate(unique_classes):
            final_map[final_idx == idx_c] = int(k.item()) - 1

        return final_map

    def _absorb_isolated_segments(self, label_map_t: Tensor) -> Tensor:
        label_map = label_map_t.cpu().numpy().astype(np.int32)
        h, w = label_map.shape
        min_pixels = int(h * w * getattr(self.config, "min_island_ratio", 0.005))

        for _ in range(10):
            absorbed_any = False
            unique_labels = np.unique(label_map)

            for k in unique_labels:
                mask = (label_map == k).astype(np.uint8)
                if not np.any(mask):
                    continue

                num, cc_labels, stats, _ = cv2.connectedComponentsWithStats(
                    mask, connectivity=8
                )

                for i in range(1, num):
                    area = stats[i, cv2.CC_STAT_AREA]
                    if area < min_pixels:
                        comp_mask = (cc_labels == i).astype(np.uint8)
                        dilated = cv2.dilate(
                            comp_mask, np.ones((3, 3), np.uint8), iterations=1
                        )
                        border = (dilated == 1) & (comp_mask == 0)

                        neighbor_labels = label_map[border]
                        neighbor_labels = neighbor_labels[neighbor_labels != k]

                        if len(neighbor_labels) > 0:
                            unique_n, counts = np.unique(
                                neighbor_labels, return_counts=True
                            )
                            dominant_n = unique_n[np.argmax(counts)]
                            label_map[comp_mask == 1] = dominant_n
                            absorbed_any = True

            if not absorbed_any:
                break

        return torch.from_numpy(label_map).to(self.device)

    def _diffusion_distance_matrix(
        self,
        eigenvectors: Tensor,
        eigenvalues: Tensor,
        segment_patch_indices: dict[int, Tensor],
        unique_labels_list: list[int],
        t: int,
    ) -> dict[tuple[int, int], float]:
        """
        Computes pairwise diffusion distances between segments.

        Diffusion distance at time t between two points i, j is:
            D_t(i,j)^2 = sum_k  lambda_k^(2t) * (phi_k(i) - phi_k(j))^2

        Here we extend this to segment-level by replacing per-point embeddings
        with per-segment mean diffusion embeddings:
            psi_k(seg) = mean over patches p in seg of  lambda_k^t * phi_k(p)

        Then:
            D_t(seg_a, seg_b)^2 = || psi(seg_a) - psi(seg_b) ||^2

        Only eigenvalues above a noise floor are included. Negative eigenvalues
        (which arise from numerical noise in eigh) are clamped to zero before
        raising to power 2t to avoid NaN.

        Returns a dict keyed by sorted (label_a, label_b) tuples.
        """
        # Use all eigenvectors — diffusion distance benefits from the full spectrum.
        # Clamp negative eigenvalues to zero (numerical noise from eigh on nearly
        # PSD matrices). Eigenvalues are in ascending order from eigh.
        lam = torch.clamp(eigenvalues, min=0.0)  # (N_eigs,)

        # Noise floor: discard eigenvectors whose eigenvalue is below 1% of max.
        # These carry no coherent signal and amplify numerical noise.
        lam_max = lam.max().item()
        noise_floor = getattr(self.config, "merge_diffusion_eig_floor", 0.01)
        valid = lam >= (noise_floor * lam_max)

        lam_valid = lam[valid]          # (n_valid,)
        evec_valid = eigenvectors[:, valid]  # (N_patches, n_valid)

        # Weights: lambda^t (we square the whole embedding difference so this
        # gives lambda^(2t) in the distance, matching the formula).
        weights = lam_valid ** t         # (n_valid,)

        # Weighted diffusion embedding for each patch: phi_k(p) * lambda_k^t
        # Shape: (N_patches, n_valid)
        diffusion_emb = evec_valid * weights.unsqueeze(0)

        # Compute mean diffusion embedding per segment
        seg_embs: dict[int, Tensor] = {}
        for label, patch_idx in segment_patch_indices.items():
            if patch_idx.numel() == 0:
                continue
            seg_embs[label] = diffusion_emb[patch_idx].mean(dim=0)  # (n_valid,)

        # Pairwise L2 distances between segment embeddings
        dist_map: dict[tuple[int, int], float] = {}
        labels_with_emb = [l for l in unique_labels_list if l in seg_embs]

        for i, la in enumerate(labels_with_emb):
            for lb in labels_with_emb[i + 1:]:
                diff = seg_embs[la] - seg_embs[lb]
                dist = torch.sqrt((diff * diff).sum()).item()
                dist_map[(la, lb)] = dist

        return dist_map

    def _merge_semantic_regions_globally_torch(
        self,
        label_map: Tensor,
        patches: Tensor,
        eigenvectors: Tensor,
        eigenvalues: Tensor,
    ) -> Tensor:
        """
        Two-stage merge:

        Stage 1 (cosine gate — unchanged behaviour):
            Merge adjacent segment pairs whose DINO centroid cosine similarity
            exceeds merge_threshold. This is the existing logic.

        Stage 2 (diffusion distance relaxation):
            For adjacent pairs whose cosine similarity falls in the range
            [merge_diffusion_cosine_floor, merge_threshold), consult diffusion
            distance as a second opinion. If diffusion distance is below
            merge_diffusion_threshold, merge.

            Pairs below merge_diffusion_cosine_floor are not considered even
            by diffusion — the features are too dissimilar to risk a merge.

        This catches over-segmentation where intra-object cosine similarity
        is 0.58-0.71: too low for the cosine gate, but the fragments
        are well-connected through intermediate patches in the affinity graph,
        producing a small diffusion distance.
        """
        cosine_threshold = getattr(self.config, "merge_threshold", 0.90)
        diffusion_cosine_floor = getattr(self.config, "merge_diffusion_cosine_floor", 0.55)
        diffusion_threshold = getattr(self.config, "merge_diffusion_threshold", 0.30)
        diffusion_t = int(getattr(self.config, "merge_diffusion_t", 2))
        use_diffusion = getattr(self.config, "merge_use_diffusion", True)

        h_p, w_p, c = patches.shape

        small_labels = (
            F.interpolate(
                label_map.unsqueeze(0).unsqueeze(0).float(),
                size=(h_p, w_p),
                mode="nearest",
            )
            .squeeze(0)
            .squeeze(0)
            .long()
        )

        unique_labels = torch.unique(label_map).cpu().numpy()
        unique_labels_list = [int(k) for k in unique_labels]
        centroids: dict[int, Tensor] = {}

        # Map each segment label to the flat patch indices it occupies.
        # Used for both centroid computation and diffusion embedding lookup.
        segment_patch_indices: dict[int, Tensor] = {}
        flat_small_labels = small_labels.flatten()  # (N_patches,)

        for k in unique_labels_list:
            idx = torch.nonzero(flat_small_labels == k, as_tuple=False).squeeze(1)
            segment_patch_indices[k] = idx
            if idx.numel() > 0:
                centroids[k] = F.normalize(
                    patches.view(-1, c)[idx].mean(dim=0), p=2, dim=0
                )

        # Find all adjacent segment pairs from pixel-resolution label map
        shift_x = label_map[:, :-1] != label_map[:, 1:]
        pairs_x = torch.stack(
            [label_map[:, :-1][shift_x], label_map[:, 1:][shift_x]], dim=1
        )
        shift_y = label_map[:-1, :] != label_map[1:, :]
        pairs_y = torch.stack(
            [label_map[:-1, :][shift_y], label_map[1:, :][shift_y]], dim=1
        )
        pairs = torch.cat([pairs_x, pairs_y], dim=0)

        if pairs.shape[0] == 0:
            return label_map

        unique_pairs = (
            torch.unique(torch.sort(pairs, dim=1)[0], dim=0).cpu().numpy()
        )

        # Identify which pairs fall in the diffusion consultation zone before
        # computing the distance matrix — avoids paying for diffusion when it
        # won't be used (e.g. all pairs already decided by cosine gate).
        diffusion_candidates: list[tuple[int, int]] = []
        cosine_merge_pairs: list[tuple[int, int]] = []

        for k1, k2 in unique_pairs:
            k1, k2 = int(k1), int(k2)
            if k1 not in centroids or k2 not in centroids:
                continue
            sim = torch.dot(centroids[k1], centroids[k2]).item()
            if sim >= cosine_threshold:
                cosine_merge_pairs.append((k1, k2))
            elif use_diffusion and sim >= diffusion_cosine_floor:
                diffusion_candidates.append((k1, k2))

        logger.debug(
            "merge: cosine_merges=%d, diffusion_candidates=%d",
            len(cosine_merge_pairs),
            len(diffusion_candidates),
        )

        # Compute diffusion distances only if there are candidates
        diff_dist_map: dict[tuple[int, int], float] = {}
        if diffusion_candidates:
            diff_dist_map = self._diffusion_distance_matrix(
                eigenvectors,
                eigenvalues,
                segment_patch_indices,
                unique_labels_list,
                diffusion_t,
            )

        parent = {k: k for k in unique_labels_list}

        def union(i: int, j: int) -> None:
            ri = self._find_iterative(parent, i)
            rj = self._find_iterative(parent, j)
            if ri != rj:
                if ri < rj:
                    parent[rj] = ri
                else:
                    parent[ri] = rj

        # Stage 1: cosine merges
        for k1, k2 in cosine_merge_pairs:
            union(k1, k2)

        # Stage 2: diffusion merges
        diffusion_merge_count = 0
        for k1, k2 in diffusion_candidates:
            key = (min(k1, k2), max(k1, k2))
            dist = diff_dist_map.get(key, float("inf"))
            if dist < diffusion_threshold:
                union(k1, k2)
                diffusion_merge_count += 1
                logger.debug(
                    "diffusion merge: labels (%d, %d), cosine=%.3f, diffusion_dist=%.4f",
                    k1,
                    k2,
                    torch.dot(centroids[k1], centroids[k2]).item(),
                    dist,
                )

        logger.debug("merge: diffusion_merges_executed=%d", diffusion_merge_count)

        mapping_changed = False
        new_label_map = label_map.clone()

        for k in unique_labels_list:
            root_k = self._find_iterative(parent, k)
            new_label_map[label_map == k] = root_k
            if root_k != k:
                mapping_changed = True

        if mapping_changed:
            unique_new = torch.unique(new_label_map)
            contiguous_map = torch.zeros_like(new_label_map)
            for idx, val in enumerate(unique_new):
                contiguous_map[new_label_map == val] = idx
            return contiguous_map

        return label_map

    def _find_iterative(self, parent: dict, i: int) -> int:
        root = i
        while parent[root] != root:
            root = parent[root]
        while parent[i] != root:
            parent[i], i = root, parent[i]
        return root

    def _smooth_boundaries(self, label_map_t: Tensor) -> Tensor:
        k_size = getattr(self.config, "boundary_smoothness", 3)
        if k_size % 2 == 0:
            k_size += 1
        if k_size <= 1:
            return label_map_t

        h, w = label_map_t.shape
        unfolded = (
            F.unfold(
                label_map_t.float().unsqueeze(0).unsqueeze(0),
                kernel_size=k_size,
                padding=k_size // 2,
            )
            .squeeze(0)
            .long()
        )

        mode_vals, _ = torch.mode(unfolded, dim=0)
        return mode_vals.view(h, w).int()

    def _extract_metrics(
        self, label_map: np.ndarray, patches: Tensor, image: np.ndarray
    ) -> list[Metric]:
        h_p, w_p, c = patches.shape
        unique_labels = np.unique(label_map)

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        img_gradient_mag = np.sqrt(grad_x**2 + grad_y**2)

        small_labels = cv2.resize(
            label_map.astype(np.float32), (w_p, h_p), interpolation=cv2.INTER_NEAREST
        ).astype(np.int32)

        centroids: dict[int, Tensor] = {}
        for k in unique_labels:
            mask = small_labels == k
            if np.any(mask):
                mask_t = torch.from_numpy(mask).to(patches.device)
                centroids[k] = F.normalize(patches[mask_t].mean(dim=0), p=2, dim=0)

        metrics: list[Metric] = []
        boundary_kernel = np.ones((3, 3), np.uint8)

        for k in unique_labels:
            mask = (label_map == k).astype(np.uint8)
            M = cv2.moments(mask)
            if M["m00"] == 0:
                continue

            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])

            eroded = cv2.erode(mask, boundary_kernel, iterations=1)
            boundary = cv2.subtract(mask, eroded)
            boundary_coords = np.where(boundary > 0)
            alignment_score = (
                float(np.mean(img_gradient_mag[boundary_coords]))
                if len(boundary_coords[0]) > 0
                else 0.0
            )

            dilated = cv2.dilate(mask, np.ones((5, 5), np.uint8))
            neighbor_mask = (dilated == 1) & (label_map != k)
            neighbors = np.unique(label_map[neighbor_mask])
            max_sim = 0.0
            best_n: int | None = None

            for n in neighbors:
                if n in centroids:
                    sim = torch.dot(centroids[k], centroids[n]).item()
                    if sim > max_sim:
                        max_sim, best_n = sim, int(n)

            metrics.append(
                {
                    "label": int(k),
                    "x": cX,
                    "y": cY,
                    "max_sim": float(max_sim),
                    "alignment_score": alignment_score,
                    "best_n": best_n,
                    "k": len(unique_labels),
                }
            )

        return metrics