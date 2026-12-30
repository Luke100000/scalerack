import math
import numbers

import numpy as np

from scalerack.algorithms.registry import register
from scalerack.exceptions import InvalidFactorError
from scalerack.image_io import ImageInput, as_image_input

RGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
XYZ_TO_RGB = np.array(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ],
    dtype=np.float64,
)
D65_WHITE = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)

LAB_DELTA = 6.0 / 29.0
LAB_DELTA_SQ = LAB_DELTA * LAB_DELTA
LAB_DELTA_CB = LAB_DELTA_SQ * LAB_DELTA

BILATERAL_SIGMA_SPACE = 0.87
BILATERAL_SIGMA_COLOR = 10.0

EPSILON_PALETTE = 1.0
EPSILON_CLUSTER = 1.6
PERTURBATION = 0.8
MAX_INNER_ITER = 30
MAX_TEMP_STEPS = 200
ALPHA_DISTANCE_SCALE = 100.0
TINY = 1e-12


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB values in ``[0, 1]`` to CIE L*a*b* (D65 illuminant)."""
    clipped = np.clip(rgb.astype(np.float64, copy=False), 0.0, 1.0)
    linear = np.where(clipped <= 0.04045, clipped / 12.92, ((clipped + 0.055) / 1.055) ** 2.4)
    xyz = (linear @ RGB_TO_XYZ.T) / D65_WHITE
    f = np.where(xyz > LAB_DELTA_CB, np.cbrt(xyz), xyz / (3.0 * LAB_DELTA_SQ) + 4.0 / 29.0)
    lightness = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack((lightness, a, b), axis=-1)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Convert CIE L*a*b* (D65 illuminant) values to sRGB in ``[0, 1]``."""
    lab64 = lab.astype(np.float64, copy=False)
    fy = (lab64[..., 0] + 16.0) / 116.0
    fx = fy + lab64[..., 1] / 500.0
    fz = fy - lab64[..., 2] / 200.0
    f = np.stack((fx, fy, fz), axis=-1)
    xyz = np.where(f > LAB_DELTA, f**3, 3.0 * LAB_DELTA_SQ * (f - 4.0 / 29.0)) * D65_WHITE
    linear = np.clip(xyz @ XYZ_TO_RGB.T, 0.0, 1.0)
    srgb = np.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * np.power(linear, 1.0 / 2.4) - 0.055,
    )
    return np.clip(srgb, 0.0, 1.0)


def principal_component(colors: np.ndarray, weights: np.ndarray) -> tuple[float, np.ndarray]:
    """Return the largest variance and unit eigenvector for weighted 3-D colors."""
    mean = weights @ colors
    diff = colors - mean
    cov = (diff * weights[:, None]).T @ diff
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    max_var = max(0.0, float(eigenvalues[-1]))
    axis = eigenvectors[:, -1]
    norm = float(np.linalg.norm(axis))
    if max_var <= TINY or norm == 0.0:
        return 0.0, np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return max_var, axis / norm


def laplacian_smooth_positions(
    pos_y: np.ndarray,
    pos_x: np.ndarray,
    input_height: int,
    input_width: int,
    smoothing: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply 4-neighbor Laplacian smoothing with mirrored boundaries."""
    if smoothing == 0.0:
        return (
            np.clip(pos_y, 0.0, input_height - 1.0),
            np.clip(pos_x, 0.0, input_width - 1.0),
        )

    up_y = np.empty_like(pos_y)
    up_x = np.empty_like(pos_x)
    up_y[0] = -1.0 - pos_y[0]
    up_x[0] = pos_x[0]
    up_y[1:] = pos_y[:-1]
    up_x[1:] = pos_x[:-1]

    down_y = np.empty_like(pos_y)
    down_x = np.empty_like(pos_x)
    down_y[-1] = 2.0 * (input_height - 0.5) - pos_y[-1]
    down_x[-1] = pos_x[-1]
    down_y[:-1] = pos_y[1:]
    down_x[:-1] = pos_x[1:]

    left_y = np.empty_like(pos_y)
    left_x = np.empty_like(pos_x)
    left_y[:, 0] = pos_y[:, 0]
    left_x[:, 0] = -1.0 - pos_x[:, 0]
    left_y[:, 1:] = pos_y[:, :-1]
    left_x[:, 1:] = pos_x[:, :-1]

    right_y = np.empty_like(pos_y)
    right_x = np.empty_like(pos_x)
    right_y[:, -1] = pos_y[:, -1]
    right_x[:, -1] = 2.0 * (input_width - 0.5) - pos_x[:, -1]
    right_y[:, :-1] = pos_y[:, 1:]
    right_x[:, :-1] = pos_x[:, 1:]

    avg_y = 0.25 * (up_y + down_y + left_y + right_y)
    avg_x = 0.25 * (up_x + down_x + left_x + right_x)

    smoothed_y = (1.0 - smoothing) * pos_y + smoothing * avg_y
    smoothed_x = (1.0 - smoothing) * pos_x + smoothing * avg_x
    return (
        np.clip(smoothed_y, 0.0, input_height - 1.0),
        np.clip(smoothed_x, 0.0, input_width - 1.0),
    )


def bilateral_filter_lab(grid_lab: np.ndarray, grid_alpha: np.ndarray) -> np.ndarray:
    """Apply a 3x3 bilateral filter over the superpixel color grid."""
    height, width = grid_lab.shape[:2]
    acc = np.zeros_like(grid_lab, dtype=np.float64)
    weight_sum = np.zeros((height, width), dtype=np.float64)
    inv_two_space_var = 1.0 / (2.0 * BILATERAL_SIGMA_SPACE * BILATERAL_SIGMA_SPACE)
    inv_two_color_var = 1.0 / (2.0 * BILATERAL_SIGMA_COLOR * BILATERAL_SIGMA_COLOR)

    for dy in (-1, 0, 1):
        dst_y0 = max(0, -dy)
        dst_y1 = height - max(0, dy)
        src_y0 = dst_y0 + dy
        src_y1 = dst_y1 + dy
        for dx in (-1, 0, 1):
            dst_x0 = max(0, -dx)
            dst_x1 = width - max(0, dx)
            src_x0 = dst_x0 + dx
            src_x1 = dst_x1 + dx

            spatial_w = math.exp(-(dy * dy + dx * dx) * inv_two_space_var)
            center = grid_lab[dst_y0:dst_y1, dst_x0:dst_x1]
            neighbor = grid_lab[src_y0:src_y1, src_x0:src_x1]
            diff = neighbor - center
            color_sq = np.sum(diff * diff, axis=-1)
            color_w = np.exp(-color_sq * inv_two_color_var)

            center_alpha = grid_alpha[dst_y0:dst_y1, dst_x0:dst_x1]
            neighbor_alpha = grid_alpha[src_y0:src_y1, src_x0:src_x1]
            alpha_w = np.where(center_alpha > 0.0, neighbor_alpha, 1.0)

            w = spatial_w * color_w * alpha_w
            acc[dst_y0:dst_y1, dst_x0:dst_x1] += w[..., None] * neighbor
            weight_sum[dst_y0:dst_y1, dst_x0:dst_x1] += w

    safe_weights = np.maximum(weight_sum, TINY)[..., None]
    return np.where(weight_sum[..., None] > TINY, acc / safe_weights, grid_lab)


def aggregate_superpixels(
    flat_labels: np.ndarray,
    flat_y: np.ndarray,
    flat_x: np.ndarray,
    flat_lab: np.ndarray,
    flat_alpha: np.ndarray,
    old_y: np.ndarray,
    old_x: np.ndarray,
    old_lab: np.ndarray,
    old_alpha: np.ndarray,
    *,
    has_alpha_variation: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-superpixel mean positions, alpha, and Lab color."""
    count = old_y.size
    counts = np.bincount(flat_labels, minlength=count).astype(np.float64)
    nonempty = counts > 0.0
    safe_counts = np.maximum(counts, 1.0)

    new_y = np.where(
        nonempty, np.bincount(flat_labels, weights=flat_y, minlength=count) / safe_counts, old_y
    )
    new_x = np.where(
        nonempty, np.bincount(flat_labels, weights=flat_x, minlength=count) / safe_counts, old_x
    )
    new_alpha = np.where(
        nonempty,
        np.bincount(flat_labels, weights=flat_alpha, minlength=count) / safe_counts,
        old_alpha,
    )

    unweighted_lab = np.column_stack(
        [
            np.bincount(flat_labels, weights=flat_lab[:, ch], minlength=count) / safe_counts
            for ch in range(3)
        ]
    )
    if has_alpha_variation:
        alpha_sum = np.bincount(flat_labels, weights=flat_alpha, minlength=count)
        safe_alpha_sum = np.maximum(alpha_sum, TINY)
        weighted_lab = np.column_stack(
            [
                np.bincount(flat_labels, weights=flat_lab[:, ch] * flat_alpha, minlength=count)
                / safe_alpha_sum
                for ch in range(3)
            ]
        )
        new_lab = np.where(
            (alpha_sum > TINY)[:, None],
            weighted_lab,
            np.where(nonempty[:, None], unweighted_lab, old_lab),
        )
    else:
        new_lab = np.where(nonempty[:, None], unweighted_lab, old_lab)

    return new_y, new_x, new_lab, new_alpha


def build_neighbor_offsets(
    home_r_1d: np.ndarray,
    home_c_1d: np.ndarray,
    output_height: int,
    output_width: int,
) -> list[tuple[slice, slice, np.ndarray]]:
    """Precompute valid contiguous pixel slices and candidate superpixel IDs per offset."""
    raw_offsets = [(0, 0)] + [
        (dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)
    ]
    offsets: list[tuple[slice, slice, np.ndarray]] = []
    for dr, dc in raw_offsets:
        cand_r = home_r_1d + dr
        valid_r = np.flatnonzero((cand_r >= 0) & (cand_r < output_height))
        if valid_r.size == 0:
            continue
        cand_c = home_c_1d + dc
        valid_c = np.flatnonzero((cand_c >= 0) & (cand_c < output_width))
        if valid_c.size == 0:
            continue
        ys = slice(int(valid_r[0]), int(valid_r[-1]) + 1)
        xs = slice(int(valid_c[0]), int(valid_c[-1]) + 1)
        cand_ids = (cand_r[ys, None] * output_width + cand_c[None, xs]).astype(np.int32)
        offsets.append((ys, xs, cand_ids))
    return offsets


def refine_superpixels(
    input_l: np.ndarray,
    input_a: np.ndarray,
    input_b: np.ndarray,
    input_alpha32: np.ndarray,
    yy32: np.ndarray,
    xx32: np.ndarray,
    flat_y: np.ndarray,
    flat_x: np.ndarray,
    flat_lab: np.ndarray,
    flat_alpha: np.ndarray,
    offsets: list[tuple[slice, slice, np.ndarray]],
    center_y: np.ndarray,
    center_x: np.ndarray,
    sp_lab: np.ndarray,
    sp_alpha: np.ndarray,
    assigned_palette_color: np.ndarray,
    *,
    spatial_weight: float,
    smoothing: float,
    has_alpha_variation: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run one modified SLIC assignment, centroid update, smoothing, and bilateral pass."""
    input_height, input_width = input_l.shape
    output_height, output_width = center_y.shape

    pal_l = np.ascontiguousarray(assigned_palette_color[:, :, 0].ravel(), dtype=np.float32)
    pal_a = np.ascontiguousarray(assigned_palette_color[:, :, 1].ravel(), dtype=np.float32)
    pal_b = np.ascontiguousarray(assigned_palette_color[:, :, 2].ravel(), dtype=np.float32)
    cy32 = np.ascontiguousarray(center_y.ravel(), dtype=np.float32)
    cx32 = np.ascontiguousarray(center_x.ravel(), dtype=np.float32)
    sp_alpha32 = np.ascontiguousarray(sp_alpha.ravel(), dtype=np.float32)
    spatial_weight32 = np.float32(spatial_weight)
    alpha_scale32 = np.float32(ALPHA_DISTANCE_SCALE)

    best_dist = np.empty((input_height, input_width), dtype=np.float32)
    labels = np.empty((input_height, input_width), dtype=np.int32)

    for idx, (ys, xs, cand_ids) in enumerate(offsets):
        dist = input_l[ys, xs] - pal_l[cand_ids]
        dist *= dist
        da = input_a[ys, xs] - pal_a[cand_ids]
        da *= da
        dist += da
        db = input_b[ys, xs] - pal_b[cand_ids]
        db *= db
        dist += db
        if has_alpha_variation:
            d_alpha = input_alpha32[ys, xs] - sp_alpha32[cand_ids]
            d_alpha *= alpha_scale32
            d_alpha *= d_alpha
            dist += d_alpha
        np.sqrt(dist, out=dist)

        dy = yy32[ys, xs] - cy32[cand_ids]
        dy *= dy
        dx = xx32[ys, xs] - cx32[cand_ids]
        dx *= dx
        dy += dx
        np.sqrt(dy, out=dy)
        dy *= spatial_weight32
        dist += dy

        if idx == 0:
            best_dist = dist
            labels = cand_ids.copy()
        else:
            bd_view = best_dist[ys, xs]
            mask = dist < bd_view
            bd_view[mask] = dist[mask]
            labels_view = labels[ys, xs]
            labels_view[mask] = cand_ids[mask]

    new_y, new_x, new_lab, new_alpha = aggregate_superpixels(
        labels.ravel(),
        flat_y,
        flat_x,
        flat_lab,
        flat_alpha,
        center_y.ravel(),
        center_x.ravel(),
        sp_lab.reshape(-1, 3),
        sp_alpha.ravel(),
        has_alpha_variation=has_alpha_variation,
    )
    smoothed_y, smoothed_x = laplacian_smooth_positions(
        new_y.reshape(output_height, output_width),
        new_x.reshape(output_height, output_width),
        input_height,
        input_width,
        smoothing,
    )
    mean_lab_grid = new_lab.reshape(output_height, output_width, 3)
    new_alpha_grid = new_alpha.reshape(output_height, output_width)
    smoothed_lab_grid = bilateral_filter_lab(mean_lab_grid, new_alpha_grid)
    return smoothed_y, smoothed_x, mean_lab_grid, smoothed_lab_grid, new_alpha_grid


def superpixel_weights(sp_alpha_flat: np.ndarray) -> np.ndarray:
    """Return normalized superpixel weights, downweighting transparent regions."""
    total_alpha = float(sp_alpha_flat.sum())
    if total_alpha > TINY:
        return sp_alpha_flat / total_alpha
    return np.full(sp_alpha_flat.size, 1.0 / sp_alpha_flat.size, dtype=np.float64)


def associate_palette(
    smoothed_lab_flat: np.ndarray,
    colors: np.ndarray,
    priors: np.ndarray,
    temperature: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute soft assignments ``P(c_k | p_s)`` and hard argmax indices."""
    diff = smoothed_lab_flat[:, None, :] - colors[None, :, :]
    sq_dist = np.sum(diff * diff, axis=-1)
    log_w = np.log(np.maximum(priors, 1e-300))[None, :] - sq_dist / temperature
    log_w -= log_w.max(axis=1, keepdims=True)
    exp_w = np.exp(log_w)
    prob = exp_w / np.sum(exp_w, axis=1, keepdims=True)
    return prob, np.argmax(prob, axis=1)


def refine_palette(
    smoothed_lab_flat: np.ndarray,
    prob: np.ndarray,
    p_s: np.ndarray,
    colors: np.ndarray,
    priors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Update palette colors and priors from soft assignments."""
    weighted_prob = prob * p_s[:, None]
    new_priors = weighted_prob.sum(axis=0)
    safe_priors = np.maximum(new_priors, TINY)
    weighted_sum = weighted_prob.T @ smoothed_lab_flat
    new_colors = np.where(
        (new_priors > TINY)[:, None],
        weighted_sum / safe_priors[:, None],
        colors,
    )
    delta = float(np.sum(np.linalg.norm(new_colors - colors, axis=1)))
    prior_total = float(new_priors.sum())
    norm_priors = new_priors / prior_total if prior_total > TINY else priors
    return new_colors, norm_priors, delta


def merge_subcluster_pairs(colors: np.ndarray, priors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Collapse consecutive subcluster pairs into single prior-weighted colors."""
    even_c = colors[0::2]
    odd_c = colors[1::2]
    even_p = priors[0::2]
    odd_p = priors[1::2]
    merged_p = even_p + odd_p
    safe_p = np.maximum(merged_p, TINY)
    weighted = (even_c * even_p[:, None] + odd_c * odd_p[:, None]) / safe_p[:, None]
    fallback = 0.5 * (even_c + odd_c)
    merged_c = np.where((merged_p > TINY)[:, None], weighted, fallback)
    total_p = float(merged_p.sum())
    if total_p > TINY:
        merged_p = merged_p / total_p
    return merged_c, merged_p


def expand_palette(
    smoothed_lab_flat: np.ndarray,
    prob: np.ndarray,
    p_s: np.ndarray,
    colors: np.ndarray,
    priors: np.ndarray,
    max_palette_size: int,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Split separated subcluster pairs and perturb remaining logical clusters."""
    n_logical = len(colors) // 2
    pair_dist = np.linalg.norm(colors[0::2] - colors[1::2], axis=1)
    candidates = [k for k in range(n_logical) if pair_dist[k] > EPSILON_CLUSTER]
    candidates.sort(key=lambda k: float(pair_dist[k]), reverse=True)
    budget = max_palette_size - n_logical
    split_set = set(candidates[:budget])

    logical_colors: list[np.ndarray] = []
    logical_priors: list[float] = []
    logical_resps: list[np.ndarray] = []

    for k in range(n_logical):
        i0 = 2 * k
        i1 = i0 + 1
        if k in split_set:
            logical_colors.append(colors[i0])
            logical_priors.append(float(priors[i0]))
            logical_resps.append(prob[:, i0])
            logical_colors.append(colors[i1])
            logical_priors.append(float(priors[i1]))
            logical_resps.append(prob[:, i1])
        else:
            p_merged = float(priors[i0] + priors[i1])
            if p_merged > TINY:
                c_merged = (colors[i0] * priors[i0] + colors[i1] * priors[i1]) / p_merged
            else:
                c_merged = 0.5 * (colors[i0] + colors[i1])
            logical_colors.append(c_merged)
            logical_priors.append(p_merged)
            logical_resps.append(prob[:, i0] + prob[:, i1])

    if len(logical_colors) >= max_palette_size:
        new_colors = np.stack(logical_colors, axis=0)
        new_priors = np.array(logical_priors, dtype=np.float64)
        total_p = float(new_priors.sum())
        if total_p > TINY:
            new_priors /= total_p
        return new_colors, new_priors, True

    sub_colors: list[np.ndarray] = []
    sub_priors: list[float] = []
    for c, p, resp in zip(logical_colors, logical_priors, logical_resps, strict=True):
        w = resp * p_s
        w_sum = float(w.sum())
        if w_sum > TINY:
            _, axis = principal_component(smoothed_lab_flat, w / w_sum)
        else:
            axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        offset = 0.5 * PERTURBATION * axis
        sub_colors.append(c + offset)
        sub_colors.append(c - offset)
        sub_priors.append(0.5 * p)
        sub_priors.append(0.5 * p)

    new_priors = np.array(sub_priors, dtype=np.float64)
    total_p = float(new_priors.sum())
    if total_p > TINY:
        new_priors /= total_p
    return np.stack(sub_colors, axis=0), new_priors, False


def _validate_real(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def validate_parameters(
    *,
    palette_size: int,
    compactness: float,
    saturation: float,
    smoothing: float,
    cooling_rate: float,
    final_temperature: float,
) -> tuple[int, float, float, float, float, float]:
    if isinstance(palette_size, bool) or not isinstance(palette_size, int) or palette_size < 1:
        raise ValueError(f"palette_size must be a positive integer, got {palette_size!r}")
    compactness_f = _validate_real("compactness", compactness)
    if compactness_f < 0.0:
        raise ValueError(f"compactness must be non-negative, got {compactness!r}")
    saturation_f = _validate_real("saturation", saturation)
    if saturation_f < 0.0:
        raise ValueError(f"saturation must be non-negative, got {saturation!r}")
    smoothing_f = _validate_real("smoothing", smoothing)
    if not (0.0 <= smoothing_f <= 1.0):
        raise ValueError(f"smoothing must be in [0, 1], got {smoothing!r}")
    cooling_rate_f = _validate_real("cooling_rate", cooling_rate)
    if not (0.0 < cooling_rate_f < 1.0):
        raise ValueError(f"cooling_rate must be in (0, 1), got {cooling_rate!r}")
    final_temperature_f = _validate_real("final_temperature", final_temperature)
    if final_temperature_f <= 0.0:
        raise ValueError(f"final_temperature must be positive, got {final_temperature!r}")
    return (
        palette_size,
        compactness_f,
        saturation_f,
        smoothing_f,
        cooling_rate_f,
        final_temperature_f,
    )


@register(slow=True)
def pixelated_image_abstraction(
    image: ImageInput,
    factor: float | None = None,
    *,
    width: int | None = None,
    height: int | None = None,
    palette_size: int = 16,
    compactness: float = 45.0,
    saturation: float = 1.1,
    smoothing: float = 0.4,
    cooling_rate: float = 0.7,
    final_temperature: float = 1.0,
) -> ImageInput:
    """Downscale into reduced-palette pixel art (Gerstner et al. 2012).

    Jointly optimizes a modified SLIC superpixel grid and a compact CIE L*a*b*
    color palette via mass-constrained deterministic annealing, with Laplacian
    position smoothing, bilateral superpixel color filtering, and optional
    chroma saturation post-processing.

    Args:
        palette_size: Maximum number of colors in the output palette.
        compactness: Spatial regularity weight in the modified SLIC distance
            metric (higher values produce more uniform grid cells).
        saturation: Multiplier applied to CIE a* and b* channels of the final
            palette before converting back to sRGB.
        smoothing: 4-neighbor Laplacian smoothing factor in ``[0, 1]`` for
            superpixel centers.
        cooling_rate: Multiplicative temperature decay factor per annealing
            stage, strictly in ``(0, 1)``.
        final_temperature: Stopping temperature for deterministic annealing.
    """
    (
        palette_size,
        compactness,
        saturation,
        smoothing,
        cooling_rate,
        final_temperature,
    ) = validate_parameters(
        palette_size=palette_size,
        compactness=compactness,
        saturation=saturation,
        smoothing=smoothing,
        cooling_rate=cooling_rate,
        final_temperature=final_temperature,
    )

    image_input = as_image_input(image)
    rgba = image_input.rgba().astype(np.float64)
    rgb = np.clip(rgba[:, :, :3], 0.0, 1.0)
    alpha = np.clip(rgba[:, :, 3], 0.0, 1.0)

    input_height, input_width = rgb.shape[:2]
    output_width, output_height = image_input.get_target_dimensions(width, height, factor)
    if output_width > input_width or output_height > input_height:
        raise InvalidFactorError("pixelated_image_abstraction only supports downscaling.")

    k_sp = output_height * output_width
    effective_palette_size = min(palette_size, k_sp)
    has_alpha_variation = bool(alpha.min() < 1.0 - 1e-6)

    input_lab = rgb_to_lab(rgb)
    sx = input_width / output_width
    sy = input_height / output_height
    grid_step = math.sqrt(sx * sy)
    spatial_weight = compactness / grid_step

    yy, xx = np.indices((input_height, input_width), dtype=np.float64)
    home_r_1d = np.minimum(
        (np.arange(input_height, dtype=np.float64) / sy).astype(np.int32),
        output_height - 1,
    )
    home_c_1d = np.minimum(
        (np.arange(input_width, dtype=np.float64) / sx).astype(np.int32),
        output_width - 1,
    )
    offsets = build_neighbor_offsets(home_r_1d, home_c_1d, output_height, output_width)

    input_l = np.ascontiguousarray(input_lab[:, :, 0], dtype=np.float32)
    input_a = np.ascontiguousarray(input_lab[:, :, 1], dtype=np.float32)
    input_b = np.ascontiguousarray(input_lab[:, :, 2], dtype=np.float32)
    input_alpha32 = np.ascontiguousarray(alpha, dtype=np.float32)
    yy32 = np.ascontiguousarray(yy, dtype=np.float32)
    xx32 = np.ascontiguousarray(xx, dtype=np.float32)
    flat_y = yy.ravel()
    flat_x = xx.ravel()
    flat_lab = input_lab.reshape(-1, 3)
    flat_alpha = alpha.ravel()

    init_y = (np.arange(output_height, dtype=np.float64) + 0.5) * sy - 0.5
    init_x = (np.arange(output_width, dtype=np.float64) + 0.5) * sx - 0.5
    center_y, center_x = np.meshgrid(init_y, init_x, indexing="ij")

    init_labels = (home_r_1d[:, None] * output_width + home_c_1d[None, :]).ravel()
    zeros_lab = np.zeros((k_sp, 3), dtype=np.float64)
    zeros_alpha = np.zeros(k_sp, dtype=np.float64)
    _, _, init_lab, init_alpha = aggregate_superpixels(
        init_labels,
        flat_y,
        flat_x,
        flat_lab,
        flat_alpha,
        center_y.ravel(),
        center_x.ravel(),
        zeros_lab,
        zeros_alpha,
        has_alpha_variation=has_alpha_variation,
    )
    sp_lab = init_lab.reshape(output_height, output_width, 3)
    sp_alpha = init_alpha.reshape(output_height, output_width)
    smoothed_lab = bilateral_filter_lab(sp_lab, sp_alpha)
    smoothed_lab_flat = smoothed_lab.reshape(-1, 3)

    alpha_total = float(flat_alpha.sum())
    input_weights = (
        flat_alpha / alpha_total
        if alpha_total > TINY
        else np.full(flat_alpha.size, 1.0 / flat_alpha.size, dtype=np.float64)
    )
    max_var, main_axis = principal_component(flat_lab, input_weights)
    critical_temp = 2.0 * max_var
    temperature = max(1.1 * critical_temp, final_temperature)

    p_s = superpixel_weights(sp_alpha.ravel())
    c0 = p_s @ smoothed_lab_flat
    if effective_palette_size == 1:
        palette_full = True
        colors = c0[None, :].copy()
        priors = np.array([1.0], dtype=np.float64)
    else:
        palette_full = False
        offset = 0.5 * PERTURBATION * main_axis
        colors = np.vstack([c0 + offset, c0 - offset])
        priors = np.array([0.5, 0.5], dtype=np.float64)

    assigned_palette_color = np.broadcast_to(c0, (output_height, output_width, 3)).copy()

    for _ in range(MAX_TEMP_STEPS):
        prob = np.ones((k_sp, len(colors)), dtype=np.float64) / len(colors)
        for _ in range(MAX_INNER_ITER):
            center_y, center_x, sp_lab, smoothed_lab, sp_alpha = refine_superpixels(
                input_l,
                input_a,
                input_b,
                input_alpha32,
                yy32,
                xx32,
                flat_y,
                flat_x,
                flat_lab,
                flat_alpha,
                offsets,
                center_y,
                center_x,
                sp_lab,
                sp_alpha,
                assigned_palette_color,
                spatial_weight=spatial_weight,
                smoothing=smoothing,
                has_alpha_variation=has_alpha_variation,
            )
            smoothed_lab_flat = smoothed_lab.reshape(-1, 3)
            p_s = superpixel_weights(sp_alpha.ravel())
            prob, best_idx = associate_palette(smoothed_lab_flat, colors, priors, temperature)
            assigned_palette_color = colors[best_idx].reshape(output_height, output_width, 3)
            colors, priors, palette_delta = refine_palette(
                smoothed_lab_flat, prob, p_s, colors, priors
            )
            if palette_delta < EPSILON_PALETTE:
                break

        temperature *= cooling_rate
        if temperature < final_temperature:
            break

        if not palette_full:
            colors, priors, palette_full = expand_palette(
                smoothed_lab_flat,
                prob,
                p_s,
                colors,
                priors,
                effective_palette_size,
            )

    if not palette_full:
        colors, priors = merge_subcluster_pairs(colors, priors)

    diff = smoothed_lab_flat[:, None, :] - colors[None, :, :]
    sq_dist = np.sum(diff * diff, axis=-1)
    final_idx = np.argmin(sq_dist, axis=1)

    final_palette = colors.copy()
    final_palette[:, 1] *= saturation
    final_palette[:, 2] *= saturation

    out_lab = final_palette[final_idx].reshape(output_height, output_width, 3)
    out_rgb = lab_to_rgb(out_lab)
    out_alpha = np.clip(sp_alpha, 0.0, 1.0)
    return image_input.from_numpy(np.dstack([out_rgb, out_alpha]))
