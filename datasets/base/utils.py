import cv2
import numpy as np
from scipy.ndimage.measurements import label
import PIL
import torch
from datasets.base.transforms import inverse_ImgNorm, inverse_CustomNorm
import math
from torch.utils.data.dataloader import default_collate
import random


def tensor2pil(img):
    if -1 <= img.min() <= 0:
        img_ = inverse_ImgNorm(img)
    elif img.min() < -1:
        img_ = inverse_CustomNorm(img)
    else:
        img_ = img
    return PIL.Image.fromarray(
        (img_.detach().cpu().numpy() * 255).astype(np.uint8).transpose(1, 2, 0)
    )


PATTERN_IDS = {
    "random": 0,
    "velodyne": 1,
    "sfm": 2,
    "denoise": 3,
    "superresolution": 4,
    "allzero": 5,
    "identity": 6,
}


def tensor2numpy(img):
    if -1 <= img.min() <= 0:
        img_ = inverse_ImgNorm(img)
    elif img.min() < -1:
        img_ = inverse_CustomNorm(img)
    else:
        img_ = img
    return (img_.detach().cpu().numpy() * 255).astype(np.uint8).transpose(1, 2, 0)


FULL_KERNEL_3 = np.ones((3, 3), np.uint8)
FULL_KERNEL_5 = np.ones((5, 5), np.uint8)
FULL_KERNEL_7 = np.ones((7, 7), np.uint8)
FULL_KERNEL_9 = np.ones((9, 9), np.uint8)
FULL_KERNEL_13 = np.ones((13, 13), np.uint8)
FULL_KERNEL_25 = np.ones((25, 25), np.uint8)
FULL_KERNEL_31 = np.ones((31, 31), np.uint8)
CROSS_KERNEL_3 = np.asarray([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
CROSS_KERNEL_5 = np.asarray(
    [
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
        [1, 1, 1, 1, 1],
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
    ],
    dtype=np.uint8,
)
DIAMOND_KERNEL_5 = np.array(
    [
        [0, 0, 1, 0, 0],
        [0, 1, 1, 1, 0],
        [1, 1, 1, 1, 1],
        [0, 1, 1, 1, 0],
        [0, 0, 1, 0, 0],
    ],
    dtype=np.uint8,
)
CROSS_KERNEL_7 = np.asarray(
    [
        [0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0],
    ],
    dtype=np.uint8,
)
DIAMOND_KERNEL_7 = np.asarray(
    [
        [0, 0, 0, 1, 0, 0, 0],
        [0, 0, 1, 1, 1, 0, 0],
        [0, 1, 1, 1, 1, 1, 0],
        [1, 1, 1, 1, 1, 1, 1],
        [0, 1, 1, 1, 1, 1, 0],
        [0, 0, 1, 1, 1, 0, 0],
        [0, 0, 0, 1, 0, 0, 0],
    ],
    dtype=np.uint8,
)
DIAMOND_KERNEL_9 = np.asarray(
    [
        [0, 0, 0, 0, 1, 0, 0, 0, 0],
        [0, 0, 0, 1, 1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1, 1, 1, 0, 0],
        [0, 1, 1, 1, 1, 1, 1, 1, 0],
        [1, 1, 1, 1, 1, 1, 1, 1, 1],
        [0, 1, 1, 1, 1, 1, 1, 1, 0],
        [0, 0, 1, 1, 1, 1, 1, 0, 0],
        [0, 0, 0, 1, 1, 1, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 0, 0],
    ],
    dtype=np.uint8,
)
DIAMOND_KERNEL_13 = np.asarray(
    [
        [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
        [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
        [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
        [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
        [0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
    ],
    dtype=np.uint8,
)


def fill_in_fast(
    depth_map,
    max_depth=100.0,
    custom_kernel=DIAMOND_KERNEL_5,
    extrapolate=False,
    blur_type="bilateral",
):
    thres = 0.0001
    depth_map_original = np.copy(depth_map)
    valid_pixels = depth_map > thres
    depth_map[valid_pixels] = max_depth - depth_map[valid_pixels]
    depth_map = cv2.dilate(depth_map, custom_kernel)
    depth_map = cv2.morphologyEx(depth_map, cv2.MORPH_CLOSE, FULL_KERNEL_5)
    empty_pixels = depth_map < thres
    dilated = cv2.dilate(depth_map, FULL_KERNEL_7)
    depth_map[empty_pixels] = dilated[empty_pixels]
    if extrapolate:
        top_row_pixels = np.argmax(depth_map > thres, axis=0)
        top_pixel_values = depth_map[top_row_pixels, range(depth_map.shape[1])]
        for pixel_col_idx in range(depth_map.shape[1]):
            depth_map[0 : top_row_pixels[pixel_col_idx], pixel_col_idx] = (
                top_pixel_values[pixel_col_idx]
            )
    empty_pixels = depth_map < thres
    dilated = cv2.dilate(depth_map, FULL_KERNEL_31)
    depth_map[empty_pixels] = dilated[empty_pixels]
    depth_map = depth_map.astype("float32")
    depth_map = cv2.medianBlur(depth_map, 5)
    depth_map = depth_map.astype("float64")
    if blur_type == "bilateral":
        depth_map = depth_map.astype("float32")
        depth_map = cv2.bilateralFilter(depth_map, 5, 1.5, 2.0)
        depth_map = depth_map.astype("float64")
    elif blur_type == "gaussian":
        valid_pixels = depth_map > thres
        blurred = cv2.GaussianBlur(depth_map, (5, 5), 0)
        depth_map[valid_pixels] = blurred[valid_pixels]
    valid_pixels = depth_map > thres
    depth_map[valid_pixels] = max_depth - depth_map[valid_pixels]
    mask = depth_map <= thres
    if np.sum(mask) != 0:
        labeled_array, num_features = label(mask)
        for i in range(num_features):
            index = i + 1
            m = labeled_array == index
            m_dilate1 = cv2.dilate(1.0 * m, FULL_KERNEL_7)
            m_dilate2 = cv2.dilate(1.0 * m, FULL_KERNEL_13)
            m_diff = m_dilate2 - m_dilate1
            if np.sum(m_diff > 0) > 0:
                v = np.mean(depth_map[m_diff > 0])
            else:
                v = np.mean(depth_map)
            depth_map = np.ma.array(depth_map, mask=m_dilate1, fill_value=v)
            depth_map = depth_map.filled()
            depth_map = np.array(depth_map)
    else:
        depth_map = depth_map
    depth_map[depth_map_original > thres] = depth_map_original[
        depth_map_original > thres
    ]
    return depth_map


def view_name(view, batch_index=None):

    def sel(x):
        return x[batch_index] if batch_index not in (None, slice(None)) else x

    db = sel(view["dataset"])
    label = sel(view["label"])
    instance = sel(view["instance"])
    return f"{db}/{label}/{instance}"


def is_good_type(key, v):
    if isinstance(v, (str, int, tuple)):
        return (True, None)
    if v.dtype not in (
        torch.bool,
        np.float32,
        torch.float32,
        bool,
        np.int32,
        np.int64,
        np.uint8,
    ):
        return (False, f"bad v.dtype={v.dtype!r}")
    return (True, None)


def transpose_to_landscape(view):
    height, width = view["true_shape"]
    if width < height:
        assert view["img"].shape == (3, height, width)
        view["img"] = view["img"].swapaxes(1, 2)
        assert view["valid_mask"].shape == (height, width)
        view["valid_mask"] = view["valid_mask"].swapaxes(0, 1)
        assert view["depthmap"].shape == (height, width)
        view["depthmap"] = view["depthmap"].swapaxes(0, 1)
        if "normal" in view:
            assert view["normal"].shape == (height, width, 3)
            view["normal"] = view["normal"].swapaxes(0, 1)
        if "far_mask" in view:
            assert view["far_mask"].shape == (height, width)
            view["far_mask"] = view["far_mask"].swapaxes(0, 1)
        assert view["pts3d"].shape == (height, width, 3)
        view["pts3d"] = view["pts3d"].swapaxes(0, 1)
        view["camera_intrinsics"] = view["camera_intrinsics"][[1, 0, 2]]


def unified_collate_fn(batch):
    if isinstance(batch[0], dict):
        batch = [batch]
    views_num = len(batch[0])
    all_keys = batch[0][0].keys()
    batched_data = [{key: [] for key in all_keys} for _ in range(views_num)]
    for sample in batch:
        for i in range(views_num):
            for key in all_keys:
                batched_data[i][key].append(sample[i].get(key, None))
    for i in range(views_num):
        for key, data in batched_data[i].items():
            try:
                batched_data[i][key] = default_collate(data)
            except Exception:
                batched_data[i][key] = data
    return batched_data


def add_noise(dep, input_noise, generator=None):
    if input_noise != "0.0":
        if generator is None:
            generator = np.random.default_rng(None)
        if "~" in input_noise:
            noise_prob_low, noise_prob_high = input_noise.split("~")
            noise_prob_low, noise_prob_high = (
                float(noise_prob_low),
                float(noise_prob_high),
            )
        else:
            noise_prob_low, noise_prob_high = (float(input_noise), float(input_noise))
        noise_prob = generator.uniform(noise_prob_low, noise_prob_high)
        noise_mask = torch.tensor(generator.binomial(n=1, p=noise_prob, size=dep.shape))
        depth_min, depth_max = (np.percentile(dep, 10), np.percentile(dep, 90))
        noise_values = torch.tensor(
            generator.uniform(depth_min, depth_max, size=dep.shape)
        ).float()
        dep[noise_mask == 1] = noise_values[noise_mask == 1]
    return dep


def _find_all_resolutions(aspect_ratio_range, pixel_count_range, patch_size):
    min_ar, max_ar = aspect_ratio_range
    min_pixels, max_pixels = pixel_count_range
    if patch_size <= 0:
        raise ValueError("patch_size must be positive.")
    valid_resolutions = set()
    min_w_bound = int(math.sqrt(min_pixels * min_ar))
    max_w_bound = int(math.sqrt(max_pixels * max_ar))
    start_w = min_w_bound // patch_size * patch_size
    end_w = (max_w_bound + patch_size - 1) // patch_size * patch_size
    for width in range(start_w, end_w + 1, patch_size):
        if width == 0:
            continue
        h_from_ar_min = width / max_ar
        h_from_ar_max = width / min_ar
        h_from_pixels_min = min_pixels / width
        h_from_pixels_max = max_pixels / width
        min_h = max(h_from_ar_min, h_from_pixels_min)
        max_h = min(h_from_ar_max, h_from_pixels_max)
        start_h = math.ceil(min_h / patch_size) * patch_size
        end_h = math.floor(max_h / patch_size) * patch_size
        for height in range(start_h, end_h + 1, patch_size):
            if height == 0:
                continue
            pixels = width * height
            aspect_ratio = width / height
            if min_pixels <= pixels <= max_pixels and min_ar <= aspect_ratio <= max_ar:
                valid_resolutions.add((width, height))
    return list(valid_resolutions)


def sample_resolutions(
    aspect_ratio_range=(0.5, 2.0),
    pixel_count_range=(250000, 500000),
    patch_size=1,
    num_resolutions=5,
    seed=None,
    base_resolution=[],
):
    rng = np.random.default_rng(seed=seed)
    resolutions = set(base_resolution)
    if num_resolutions == -1:
        all_res = _find_all_resolutions(
            aspect_ratio_range, pixel_count_range, patch_size
        )
        resolutions.update(all_res)
        return sorted(list(resolutions))
    while len(resolutions) < num_resolutions:
        aspect_ratio = rng.uniform(*aspect_ratio_range)
        pixel_count = rng.uniform(*pixel_count_range)
        height = math.sqrt(pixel_count / aspect_ratio)
        width = aspect_ratio * height
        height = int(round(height / patch_size) * patch_size)
        width = int(round(width / patch_size) * patch_size)
        resolutions.add((width, height))
    return list(resolutions)


def rodrigues_to_rotation_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
    angle = torch.linalg.norm(axis_angle, dim=-1, keepdim=True)
    axis = axis_angle / (angle + 1e-08)
    is_zero_angle = angle.squeeze(-1) < 1e-08
    cos_angle = torch.cos(angle)
    sin_angle = torch.sin(angle)
    zeros = torch.zeros_like(angle)
    k_x, k_y, k_z = (axis[..., 0:1], axis[..., 1:2], axis[..., 2:3])
    K = torch.cat([zeros, -k_z, k_y, k_z, zeros, -k_x, -k_y, k_x, zeros], dim=-1).view(
        *axis.shape[:-1], 3, 3
    )
    identity = torch.eye(3, device=axis.device, dtype=axis.dtype).expand(
        *axis.shape[:-1], 3, 3
    )
    K_sq = torch.matmul(K, K)
    R = identity + sin_angle.unsqueeze(-1) * K + (1 - cos_angle.unsqueeze(-1)) * K_sq
    R[is_zero_angle] = torch.eye(3, device=axis.device, dtype=axis.dtype)
    return R


def add_pose_noise_torch(
    poses_c2w: torch.Tensor,
    translation_noise_std: float = 0.01,
    rotation_noise_std_deg: float = 1.0,
) -> torch.Tensor:
    if poses_c2w.ndim != 4 or poses_c2w.shape[-2:] != (4, 4):
        raise ValueError("Input poses tensor must have shape (B, N, 4, 4)")
    B, N = (poses_c2w.shape[0], poses_c2w.shape[1])
    device = poses_c2w.device
    dtype = poses_c2w.dtype
    poses_noisy = poses_c2w.clone()
    translation_noise = (
        torch.randn(B, N, 3, device=device, dtype=dtype) * translation_noise_std
    )
    poses_noisy[..., :3, 3] += translation_noise
    rotation_noise_std_rad = math.radians(rotation_noise_std_deg)
    rotation_vectors = (
        torch.randn(B, N, 3, device=device, dtype=dtype) * rotation_noise_std_rad
    )
    noise_rotation_matrices = rodrigues_to_rotation_matrix(rotation_vectors)
    original_rotation_matrices = poses_c2w[..., :3, :3]
    noisy_rotation_matrices = torch.matmul(
        noise_rotation_matrices, original_rotation_matrices
    )
    poses_noisy[..., :3, :3] = noisy_rotation_matrices
    return poses_noisy


def add_randomized_pose_noise_torch(
    poses_c2w: torch.Tensor,
    trans_std_range: tuple[float, float] = (0.0, 0.05),
    rot_std_deg_range: tuple[float, float] = (0.0, 2.0),
) -> torch.Tensor:
    random_trans_std = random.uniform(trans_std_range[0], trans_std_range[1])
    random_rot_std_deg = random.uniform(rot_std_deg_range[0], rot_std_deg_range[1])
    return add_pose_noise_torch(
        poses_c2w,
        translation_noise_std=random_trans_std,
        rotation_noise_std_deg=random_rot_std_deg,
    )


def normalize_poses(
    poses: torch.Tensor,
    only_translation: bool = False,
    augment: bool = False,
    rotation_range: float = 15.0,
    translation_range: float = 0.1,
    scale_range: tuple = (0.9, 1.1),
):
    B, N, _, _ = poses.shape
    device = poses.device
    rotations = poses[:, :, :3, :3]
    translations = poses[:, :, :3, 3]
    centroid = torch.mean(translations, dim=1, keepdim=True)
    translations_centered = translations - centroid
    if only_translation:
        scale = torch.ones((B, 1), device=device)
    else:
        scale = torch.mean(
            torch.linalg.norm(translations_centered, dim=2), dim=1, keepdim=True
        )
        scale = scale + 1e-08
    translations_normalized = translations_centered / scale.unsqueeze(-1)
    normalized_poses = torch.clone(poses)
    normalized_poses[:, :, :3, 3] = translations_normalized
    if augment:
        angle_deg = (torch.rand(B, device=device) - 0.5) * 2 * rotation_range
        angle_rad = torch.deg2rad(angle_deg)
        cos_a = torch.cos(angle_rad)
        sin_a = torch.sin(angle_rad)
        random_rot_mats = torch.eye(3, device=device).unsqueeze(0).repeat(B, 1, 1)
        random_rot_mats[:, 0, 0] = cos_a
        random_rot_mats[:, 0, 2] = sin_a
        random_rot_mats[:, 2, 0] = -sin_a
        random_rot_mats[:, 2, 2] = cos_a
        augmented_rotations = torch.matmul(
            random_rot_mats.unsqueeze(1), normalized_poses[:, :, :3, :3]
        )
        augmented_translations = torch.matmul(
            random_rot_mats.unsqueeze(1), normalized_poses[:, :, :3, 3].unsqueeze(-1)
        ).squeeze(-1)
        random_translations = (
            (torch.rand(B, 1, 3, device=device) - 0.5) * 2 * translation_range
        )
        augmented_translations += random_translations
        random_scales = (
            torch.rand(B, 1, 1, device=device) * (scale_range[1] - scale_range[0])
            + scale_range[0]
        )
        augmented_translations *= random_scales
        scale /= random_scales[..., 0]
        augmented_poses = (
            torch.eye(4, device=device).unsqueeze(0).unsqueeze(0).repeat(B, N, 1, 1)
        )
        augmented_poses[:, :, :3, :3] = augmented_rotations
        augmented_poses[:, :, :3, 3] = augmented_translations
    return (normalized_poses, scale)
