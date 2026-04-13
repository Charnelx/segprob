import logging
import torch
import torch.nn.functional as F
from torch import Tensor
from segprob.config import SegmentationConfig

logger = logging.getLogger(__name__)


class SpectralClusterer:
    def __init__(self, config: SegmentationConfig) -> None:
        self.config = config

    def cluster(self, patches: Tensor) -> tuple[Tensor, int, Tensor, Tensor]:
        """
        Returns:
            labels:       (h, w) int patch-level cluster assignments
            dynamic_K:    number of clusters chosen
            eigenvectors: (N, N_extracted) full eigenvector matrix of W_norm,
                          columns in ascending eigenvalue order — used downstream
                          for diffusion distance computation
            vals:         (N_extracted,) corresponding eigenvalues
        """
        h, w, c = patches.shape
        N = h * w
        X = patches.view(N, c)

        sim = torch.mm(X, X.T)

        W = torch.clamp(sim, min=0.0) ** 3

        threshold = getattr(self.config, "wormhole_threshold", 0.65)
        W = torch.where(sim > threshold, W, torch.zeros_like(W))
        W.fill_diagonal_(0.0)

        D = W.sum(dim=1)
        D_inv_sqrt = 1.0 / (torch.sqrt(D) + 1e-8)
        W_norm = D_inv_sqrt.unsqueeze(1) * W * D_inv_sqrt.unsqueeze(0)

        vals, eigenvectors = torch.linalg.eigh(W_norm)

        if getattr(self.config, "auto_k", True):
            dynamic_K = self._estimate_k_auto(vals, eigenvectors)
        else:
            dynamic_K = self._estimate_k_manual(vals)

        V = eigenvectors[:, -dynamic_K:]
        V = F.normalize(V, p=2, dim=1)

        labels = self._kmeans(V, dynamic_K)
        return labels.view(h, w), dynamic_K, eigenvectors, vals

    def _estimate_k_auto(self, vals: Tensor, eigenvectors: Tensor) -> int:
        max_search = getattr(self.config, "auto_max_objects", 12)

        dynamic_K = self._relative_eigengap(vals, k_min=2, k_max=max_search)
        initial_K = dynamic_K

        # Stability check: verify the chosen K produces well-separated clusters
        # by measuring the mean eigenvector variance within candidate clusters.
        # If stability is poor, conservatively step K down until it improves
        # or we reach K=2.
        if getattr(self.config, "eigengap_stability_check", True):
            dynamic_K = self._stability_checked_k(
                vals, eigenvectors, dynamic_K, k_min=2
            )

        logger.debug(
            "initial_K=%s, final_K=%s, stability_check=%s",
            initial_K,
            dynamic_K,
            getattr(self.config, "eigengap_stability_check", True),
        )

        return dynamic_K

    def _estimate_k_manual(self, vals: Tensor) -> int:
        min_k = getattr(self.config, "min_objects", 2)
        max_k = getattr(self.config, "max_objects", 12)
        return self._relative_eigengap(vals, k_min=min_k, k_max=max_k)

    def _relative_eigengap(self, vals: Tensor, k_min: int, k_max: int) -> int:
        """
        Selects K by finding the largest penalized gap in the eigenvalue spectrum.
        Higher K candidates receive a logarithmic penalty to suppress noise
        fluctuations in the spectral tail and prevent extreme over-segmentation.
        """
        # Extract top (k_max + 2) eigenvalues in descending order.
        # The +2 gives us context on both sides of the search window.
        n_extract = min(k_max + 2, vals.shape[0])
        top_vals = torch.flip(vals[-n_extract:], dims=[0])

        # Raw gaps: gap[i] = drop from eigenvalue i to eigenvalue i+1.
        gaps = top_vals[:-1] - top_vals[1:]

        lo = k_min - 1
        hi = min(k_max - 1, gaps.shape[0] - 1)

        if lo > hi:
            return k_min

        window_gaps = gaps[lo : hi + 1]

        # Apply logarithmic penalty to higher K values.
        # This biases the system to prefer larger coherent objects unless
        # there is overwhelming spectral evidence for multiple smaller ones.
        k_values = torch.arange(
            k_min, k_min + len(window_gaps), device=vals.device, dtype=torch.float32
        )
        penalty = 1.0 / torch.log2(k_values + 1.0)

        penalized_gaps = window_gaps * penalty

        best_idx = torch.argmax(penalized_gaps).item()
        return k_min + int(best_idx)

    def _stability_checked_k(
        self,
        vals: Tensor,
        eigenvectors: Tensor,
        k_candidate: int,
        k_min: int,
    ) -> int:
        """
        Verifies that k_candidate produces a stable embedding by measuring
        the ratio of between-cluster spread to within-cluster spread in the
        top-k eigenvector subspace, checking for feature collisions.
        """
        # Raised threshold to demand higher cluster distinctness
        stability_threshold = getattr(self.config, "eigengap_stability_threshold", 0.55)

        k = k_candidate
        scores_log = []
        while k > k_min:
            V = eigenvectors[:, -k:]
            V = F.normalize(V, p=2, dim=1)

            # Quick k-means pass (fewer iterations — we just need a rough partition)
            labels = self._kmeans(V, k, iters=10)

            score = self._cluster_separation_score(V, labels, k)
            scores_log.append((k, score))

            if score >= stability_threshold:
                break

            k -= 1

        scores_str = ", ".join(f"K={s[0]}:{s[1]:.3f}" for s in scores_log)
        logger.debug(
            "k_candidate=%s, threshold=%s, scores=[%s], final_K=%s",
            k_candidate,
            stability_threshold,
            scores_str,
            max(k, k_min),
        )
        return max(k, k_min)

    def _cluster_separation_score(self, V: Tensor, labels: Tensor, K: int) -> float:
        """
        Computes an adapted Davies-Bouldin separation score equipped with an
        absolute collision heuristic.
        """
        if K <= 1:
            return 1.0

        centroids = torch.zeros((K, V.shape[1]), device=V.device)
        intra_dists = torch.zeros(K, device=V.device)

        for k in range(K):
            mask = labels == k
            if not mask.any():
                return 0.0
            cluster_pts = V[mask]
            centroids[k] = cluster_pts.mean(dim=0)

            # Mean distance from centroid within cluster
            intra_dists[k] = (
                1.0
                - torch.mm(
                    F.normalize(cluster_pts, p=2, dim=1),
                    F.normalize(centroids[k].unsqueeze(0), p=2, dim=1).T,
                )
            ).mean()

        centroid_sim = torch.mm(
            F.normalize(centroids, p=2, dim=1), F.normalize(centroids, p=2, dim=1).T
        )
        centroid_sim.fill_diagonal_(-1.0)
        nearest_sim = centroid_sim.max(dim=1).values

        # The collision heuristic
        # If any two semantic centroids are highly similar, this K has over-split
        # a single coherent object. Reject this K immediately by returning 0.0.
        collision_thresh = getattr(self.config, "centroid_collision_threshold", 0.85)
        if nearest_sim.max().item() > collision_thresh:
            return 0.0

        inter_dists = torch.clamp(1.0 - nearest_sim, min=1e-5)

        # Davies-Bouldin ratio: high = bad (clusters bleeding into each other)
        db_ratios = (intra_dists * 2.0) / inter_dists
        mean_db = db_ratios.mean().item()

        # Convert to a [0,1] score where higher is better
        return 1.0 / (1.0 + mean_db)

    def _kmeans(self, X: Tensor, K: int, iters: int = 50) -> Tensor:
        N = X.shape[0]

        centroids = torch.zeros((K, X.shape[1]), device=X.device)
        centroids[0] = X[0]

        distances = torch.full((N,), float("inf"), device=X.device)

        # K-Means++ initialization
        for k in range(1, K):
            sim = torch.mm(X, centroids[k - 1].unsqueeze(1)).squeeze(-1)
            dist = 1.0 - sim
            distances = torch.minimum(distances, dist)
            next_idx = torch.argmax(distances)
            centroids[k] = X[next_idx]

        labels = torch.zeros(N, dtype=torch.long, device=X.device)

        # Standard iterative phase
        for _ in range(iters):
            sim = torch.mm(X, centroids.T)
            labels = torch.argmax(sim, dim=1)

            new_centroids = torch.zeros_like(centroids)
            for k in range(K):
                mask = labels == k
                if mask.any():
                    new_centroids[k] = X[mask].mean(dim=0)
                else:
                    # Handle empty clusters by re-initializing far from global mean
                    mean_all = X.mean(dim=0, keepdim=True)
                    fallback_dist = 1.0 - torch.mm(X, mean_all.T).squeeze(-1)
                    new_centroids[k] = X[torch.argmax(fallback_dist)]

            centroids = F.normalize(new_centroids, p=2, dim=1)

        return labels