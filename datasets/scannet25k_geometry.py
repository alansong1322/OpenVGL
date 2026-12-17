from __future__ import annotations
from collections import OrderedDict
import json
from pathlib import Path
import numpy as np
from PIL import Image
from datasets.base.camera_only_dataset import CameraOnlyDataset, validate_opencv_camera


def read_intrinsic(path: Path) -> np.ndarray:
    matrix = np.loadtxt(path, dtype=np.float64)
    if matrix.shape == (4, 4):
        matrix = matrix[:3, :3]
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError(f"Malformed ScanNet intrinsic matrix: {path}")
    intrinsic = matrix.astype(np.float32)
    if intrinsic[0, 0] <= 0 or intrinsic[1, 1] <= 0:
        raise ValueError(f"Invalid ScanNet focal length: {path}")
    return intrinsic


def read_pose(path: Path) -> np.ndarray:
    pose = np.loadtxt(path, dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError(f"Malformed ScanNet camera pose: {path}")
    pose = pose.astype(np.float32)
    validate_opencv_camera(np.eye(3, dtype=np.float32), pose)
    return pose


def files_by_stem(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    result = {}
    for path in directory.iterdir():
        if not path.is_file():
            continue
        if path.stem in result:
            raise ValueError(
                f"Duplicate ScanNet frame stem in {directory}: {path.stem}"
            )
        result[path.stem] = path
    return result


def frame_sort_key(stem: str):
    try:
        return (0, int(stem))
    except ValueError:
        return (1, stem)


class ScanNet25KGeometryDataset(CameraOnlyDataset):
    MANIFEST_SCHEMA = "scannet25k_training_install_v1"
    DATASET_LABEL = "ScanNet25K"
    RELEASE_DESCRIPTION = "compact ScanNet"

    def __init__(
        self,
        data_root,
        installation_manifest=None,
        require_installation_manifest=True,
        max_cached_scenes=32,
        **kwargs,
    ):
        kwargs.setdefault("shuffle", False)
        kwargs.setdefault("min_frames", 24)
        super().__init__(**kwargs)
        self.dataset_label = self.DATASET_LABEL
        self.data_root = Path(data_root)
        self.max_cached_scenes = int(max_cached_scenes)
        self._frame_cache = None
        if self.mode != "train":
            raise ValueError(
                "The compact ScanNet installation contains training scenes only"
            )
        if not self.data_root.is_dir():
            raise FileNotFoundError(self.data_root)
        manifest_path = (
            Path(installation_manifest)
            if installation_manifest
            else self.data_root.parent.parent
            / "reports"
            / "real_geometry_transition_v1"
            / "scannet25k"
            / "scannet25k_installation.json"
        )
        manifest = None
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("schema") != self.MANIFEST_SCHEMA:
                raise ValueError(
                    f"Wrong {self.RELEASE_DESCRIPTION} installation manifest"
                )
        elif require_installation_manifest:
            raise FileNotFoundError(manifest_path)
        required = max(self.min_frames, int(self.frame_num))
        records = []
        for scene_dir in sorted(
            (path for path in self.data_root.iterdir() if path.is_dir())
        ):
            color = files_by_stem(scene_dir / "color")
            depth = files_by_stem(scene_dir / "depth")
            pose = files_by_stem(scene_dir / "pose")
            paired = sorted(set(color) & set(depth) & set(pose), key=frame_sort_key)
            valid = []
            for stem in paired:
                try:
                    read_pose(pose[stem])
                except ValueError:
                    continue
                valid.append(stem)
            if len(valid) >= required:
                records.append((scene_dir.name, tuple(valid)))
        if manifest is not None:
            installed = int(manifest.get("installed_scene_count", -1))
            discovered = sum((1 for path in self.data_root.iterdir() if path.is_dir()))
            if installed != discovered:
                raise ValueError(
                    f"{self.RELEASE_DESCRIPTION} scene inventory changed: {discovered} != {installed}"
                )
        if not records:
            raise RuntimeError(
                f"No {self.RELEASE_DESCRIPTION} training scene has {required} valid paired frames"
            )
        self.records = records
        print(
            f"[{self.dataset_label}] Found {len(records)} geometry-supervised training scenes with at least {required} valid paired frames",
            flush=True,
        )

    def __len__(self):
        return len(self.records)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_frame_cache"] = None
        return state

    def _load_frames(self, scene: str, stems: tuple[str, ...]):
        if self._frame_cache is None:
            self._frame_cache = OrderedDict()
        if scene in self._frame_cache:
            frames = self._frame_cache.pop(scene)
            self._frame_cache[scene] = frames
            return frames
        root = self.data_root / scene
        color = files_by_stem(root / "color")
        depth = files_by_stem(root / "depth")
        pose_paths = files_by_stem(root / "pose")
        intrinsic = read_intrinsic(root / "intrinsics_depth.txt")
        frames = []
        for stem in stems:
            frames.append(
                {
                    "image_path": color[stem],
                    "depth_path": depth[stem],
                    "camera_pose": read_pose(pose_paths[stem]),
                    "intrinsic": intrinsic,
                    "frame_id": stem,
                }
            )
        self._frame_cache[scene] = frames
        while len(self._frame_cache) > self.max_cached_scenes:
            self._frame_cache.popitem(last=False)
        return frames

    def _make_geometry_view(self, record, resolution, rng, label):
        image_path = Path(record["image_path"])
        image = Image.open(image_path).convert("RGB")
        with Image.open(record["depth_path"]) as depth_image:
            depth_raw = np.asarray(depth_image)
        if depth_raw.ndim != 2 or depth_raw.dtype != np.uint16:
            raise ValueError(
                f"Invalid {self.RELEASE_DESCRIPTION} depth grid: {record['depth_path']}"
            )
        depth_height, depth_width = depth_raw.shape
        image_width, image_height = image.size
        if (image_width, image_height) != (depth_width, depth_height):
            image_aspect = image_width / image_height
            depth_aspect = depth_width / depth_height
            if not np.isclose(image_aspect, depth_aspect, rtol=0.01, atol=0):
                raise ValueError(
                    f"ScanNet aligned RGB/depth aspect mismatch: {image_path}"
                )
            image = image.resize((depth_width, depth_height), Image.Resampling.LANCZOS)
        depth = depth_raw.astype(np.float32) / 1000.0
        depth[~np.isfinite(depth) | (depth <= 0)] = 0.0
        if not np.any(depth > 0):
            raise ValueError(
                f"Empty {self.RELEASE_DESCRIPTION} depth grid: {record['depth_path']}"
            )
        intrinsic = np.asarray(record["intrinsic"], dtype=np.float32).copy()
        pose = np.asarray(record["camera_pose"], dtype=np.float32).copy()
        validate_opencv_camera(intrinsic, pose)
        image, depth, intrinsic = self._crop_resize_if_necessary(
            image, depth, intrinsic, resolution, rng=rng, info=str(image_path)
        )
        return {
            "img": image,
            "depthmap": depth.astype(np.float32),
            "camera_pose": pose,
            "camera_intrinsics": intrinsic.astype(np.float32),
            "has_geometry": True,
            "dataset": self.dataset_label,
            "label": label,
            "instance": str(record["frame_id"]),
        }

    def _get_views(self, index, resolution, rng):
        scene, stems = self.records[index]
        frames = self._load_frames(scene, stems)
        indices = self._sample_indices(len(frames), rng)
        self.this_views_info = {"scene": scene, "indices": indices.tolist()}
        return [
            self._make_geometry_view(frames[int(frame)], resolution, rng, scene)
            for frame in indices
        ]
