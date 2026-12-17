from __future__ import annotations
import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence
import numpy as np
from PIL import Image
from datasets.base.base_dataset import BaseDataset

OPENGL_TO_OPENCV = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)


def opengl_c2w_to_opencv(matrix: Sequence[Sequence[float]]) -> np.ndarray:
    c2w = np.asarray(matrix, dtype=np.float64)
    if c2w.shape != (4, 4):
        raise ValueError(f"Expected a 4x4 camera transform, got {c2w.shape}")
    return (c2w @ OPENGL_TO_OPENCV).astype(np.float32)


def validate_opencv_camera(intrinsic: np.ndarray, camera_pose: np.ndarray) -> None:
    intrinsic = np.asarray(intrinsic)
    camera_pose = np.asarray(camera_pose)
    if intrinsic.shape != (3, 3):
        raise ValueError(f"Expected 3x3 intrinsics, got {intrinsic.shape}")
    if camera_pose.shape != (4, 4):
        raise ValueError(f"Expected 4x4 c2w pose, got {camera_pose.shape}")
    if not np.isfinite(intrinsic).all() or not np.isfinite(camera_pose).all():
        raise ValueError("Camera parameters contain NaN or infinity")
    if intrinsic[0, 0] <= 0 or intrinsic[1, 1] <= 0:
        raise ValueError("Camera focal lengths must be positive")
    rotation = camera_pose[:3, :3].astype(np.float64)
    orthogonal_error = np.max(np.abs(rotation.T @ rotation - np.eye(3)))
    determinant = np.linalg.det(rotation)
    if orthogonal_error > 0.002 or not np.isclose(determinant, 1.0, atol=0.002):
        raise ValueError(
            f"Invalid camera rotation: orthogonal_error={orthogonal_error:.3g}, det={determinant:.6f}"
        )


def sample_ordered_indices(
    frame_count: int,
    sample_count: int,
    rng: np.random.Generator,
    strides: Iterable[int],
) -> np.ndarray:
    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    if frame_count < sample_count:
        raise ValueError(
            f"Sequence has {frame_count} frames but {sample_count} were requested"
        )
    valid_strides = sorted(
        {
            int(stride)
            for stride in strides
            if int(stride) > 0 and 1 + (sample_count - 1) * int(stride) <= frame_count
        }
    )
    if not valid_strides:
        return np.linspace(0, frame_count - 1, sample_count, dtype=np.int64)
    stride = int(rng.choice(valid_strides))
    last_start = frame_count - 1 - (sample_count - 1) * stride
    start = int(rng.integers(0, last_start + 1))
    return start + stride * np.arange(sample_count, dtype=np.int64)


def load_nerfstudio_frames(
    transforms_path: Path,
    image_directories: Sequence[Path],
    allowed_names: set[str] | None = None,
) -> list[dict]:
    with transforms_path.open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    records = []
    for frame_index, frame in enumerate(metadata.get("frames", [])):
        file_path = frame.get("file_path")
        if not file_path:
            continue
        image_path = _resolve_image_path(
            str(file_path), transforms_path, image_directories
        )
        if image_path is None:
            continue
        if allowed_names is not None and image_path.name not in allowed_names:
            continue
        width = _metadata_number(frame, metadata, "w")
        height = _metadata_number(frame, metadata, "h")
        if width is None or height is None:
            with Image.open(image_path) as image:
                width, height = image.size
        width = int(width)
        height = int(height)
        focal_x = _metadata_number(frame, metadata, "fl_x")
        focal_y = _metadata_number(frame, metadata, "fl_y")
        if focal_x is None and "camera_angle_x" in metadata:
            focal_x = 0.5 * width / np.tan(0.5 * float(metadata["camera_angle_x"]))
        if focal_y is None and "camera_angle_y" in metadata:
            focal_y = 0.5 * height / np.tan(0.5 * float(metadata["camera_angle_y"]))
        if focal_x is None:
            raise KeyError(f"Missing fl_x in {transforms_path}")
        if focal_y is None:
            focal_y = focal_x
        center_x = _metadata_number(frame, metadata, "cx")
        center_y = _metadata_number(frame, metadata, "cy")
        center_x = width / 2.0 if center_x is None else center_x
        center_y = height / 2.0 if center_y is None else center_y
        intrinsic = np.array(
            [
                [float(focal_x), 0.0, float(center_x)],
                [0.0, float(focal_y), float(center_y)],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        camera_pose = opengl_c2w_to_opencv(frame["transform_matrix"])
        validate_opencv_camera(intrinsic, camera_pose)
        records.append(
            {
                "image_path": image_path,
                "intrinsic": intrinsic,
                "camera_pose": camera_pose,
                "source_size": (width, height),
                "frame_id": str(frame.get("colmap_im_id", frame_index)),
            }
        )
    return records


def _metadata_number(frame: Mapping, metadata: Mapping, key: str) -> float | None:
    value = frame.get(key, metadata.get(key))
    return None if value is None else float(value)


def _resolve_image_path(
    value: str, transforms_path: Path, image_directories: Sequence[Path]
) -> Path | None:
    raw = Path(value)
    candidates = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.extend(
            [transforms_path.parent / raw, transforms_path.parent.parent / raw]
        )
        candidates.extend((directory / raw.name for directory in image_directories))
    expanded = []
    for candidate in candidates:
        expanded.append(candidate)
        if candidate.suffix == "":
            expanded.extend(
                (
                    candidate.with_suffix(suffix)
                    for suffix in (".JPG", ".jpg", ".png", ".jpeg")
                )
            )
    for candidate in expanded:
        candidate = candidate.resolve(strict=False)
        if candidate.is_file():
            return candidate
    return None


class CameraOnlyDataset(BaseDataset):

    def __init__(self, strides=(1, 2, 4, 8), min_frames=24, **kwargs):
        kwargs.setdefault("shuffle", False)
        super().__init__(**kwargs)
        self.strides = tuple((int(value) for value in strides))
        self.min_frames = int(min_frames)
        if self.min_frames < 2:
            raise ValueError("min_frames must be at least two")

    def _sample_indices(self, frame_count, rng):
        return sample_ordered_indices(
            frame_count, int(self.frame_num), rng, self.strides
        )

    def _make_camera_view(self, record: Mapping, resolution, rng, label: str) -> dict:
        image_path = Path(record["image_path"])
        image = Image.open(image_path).convert("RGB")
        actual_width, actual_height = image.size
        intrinsic = np.asarray(record["intrinsic"], dtype=np.float32).copy()
        source_width, source_height = record.get("source_size", image.size)
        if source_width <= 0 or source_height <= 0:
            raise ValueError(f"Invalid source size for {image_path}")
        intrinsic[0] *= actual_width / float(source_width)
        intrinsic[1] *= actual_height / float(source_height)
        camera_pose = np.asarray(record["camera_pose"], dtype=np.float32)
        validate_opencv_camera(intrinsic, camera_pose)
        depthmap = np.zeros((actual_height, actual_width), dtype=np.float32)
        image, depthmap, intrinsic = self._crop_resize_if_necessary(
            image, depthmap, intrinsic, resolution, rng=rng, info=str(image_path)
        )
        return {
            "img": image,
            "depthmap": depthmap.astype(np.float32),
            "camera_pose": camera_pose.copy(),
            "camera_intrinsics": intrinsic.astype(np.float32),
            "has_geometry": False,
            "dataset": self.dataset_label,
            "label": label,
            "instance": str(record["frame_id"]),
        }
