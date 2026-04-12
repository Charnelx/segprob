import numpy as np
import cv2
from sklearn.decomposition import PCA
from torch import Tensor


def colorize_labels(label_map: np.ndarray) -> np.ndarray:
    """Colorize label map with random colors per label."""
    h, w = label_map.shape
    output = np.zeros((h, w, 3), dtype=np.uint8)
    labels = np.unique(label_map)
    rng = np.random.default_rng(42)
    colors = {
        label: rng.integers(0, 255, size=3, dtype=np.uint8)
        for label in labels
        if label != -1
    }
    for label, color in colors.items():
        output[label_map == label] = color
    return output


def overlay_boundaries(image: np.ndarray, label_map: np.ndarray) -> np.ndarray:
    """Overlay red boundaries where labels change."""
    boundaries = np.zeros_like(label_map, dtype=np.uint8)
    h, w = label_map.shape
    for x in range(h - 1):
        for y in range(w - 1):
            if (
                label_map[x, y] != label_map[x + 1, y]
                or label_map[x, y] != label_map[x, y + 1]
            ):
                boundaries[x, y] = 255
    overlay = image.copy()
    overlay[boundaries == 255] = [255, 0, 0]
    return overlay


def draw_metrics(image: np.ndarray, metrics: list[dict]) -> np.ndarray:
    """Overlay the Region ID and its highest similarity to an adjacent neighbor."""
    out = image.copy()
    for m in metrics:
        x, y = m["x"], m["y"]
        line1 = f"ID: {m['label']}"
        line2 = (
            f"Sim->{m['best_n']}: {m['max_sim']:.2f}"
            if m["best_n"] != -1
            else "Sim: N/A"
        )

        cv2.putText(
            out, line1, (x - 20, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2
        )
        cv2.putText(
            out, line2, (x - 20, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2
        )

        cv2.putText(
            out,
            line1,
            (x - 20, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            1,
        )
        cv2.putText(
            out,
            line2,
            (x - 20, y + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 0),
            1,
        )
    return out


def visualize_all(
    image: np.ndarray, label_map: np.ndarray, metrics: list[dict] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Generate colored labels and boundary overlay with optional metrics."""
    colored = colorize_labels(label_map)
    overlay = overlay_boundaries(image, label_map)

    if metrics is not None:
        colored = draw_metrics(colored, metrics)
        overlay = draw_metrics(overlay, metrics)

    return colored, overlay


def compute_pca_heatmap(patches: Tensor) -> np.ndarray:
    H, W, D = patches.shape
    patches_flat = patches.reshape(-1, D).cpu().numpy()

    pca = PCA(n_components=3)
    components = pca.fit_transform(patches_flat)

    components = components - components.min(axis=0)
    max_vals = components.max(axis=0)
    max_vals[max_vals == 0] = 1
    components = components / max_vals

    rgb = (components * 255).astype(np.uint8)
    return rgb.reshape(H, W, 3)


def compute_attention_heatmap(attention: Tensor) -> np.ndarray:
    attention_np = attention.cpu().numpy()

    attention_np = (attention_np - attention_np.min()) / (
        attention_np.max() - attention_np.min() + 1e-8
    )

    heatmap = cv2.applyColorMap((attention_np * 255).astype(np.uint8), cv2.COLORMAP_JET)

    return cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
