from __future__ import annotations
import json
from collections import OrderedDict
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp
from datasets.base.camera_only_dataset import CameraOnlyDataset, validate_opencv_camera


def read_arkit_trajectory(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            values = np.fromstring(line, sep=" ", dtype=np.float64)
            if values.shape != (7,) or not np.isfinite(values).all():
                raise ValueError(
                    f"Malformed ARKit trajectory row {line_number} in {path}"
                )
            rows.append(values)
    if len(rows) < 2:
        raise ValueError(f"ARKit trajectory is too short: {path}")
    array = np.stack(rows)
    timestamps = array[:, 0]
    if np.any(np.diff(timestamps) <= 0):
        raise ValueError(
            f"ARKit trajectory timestamps are not strictly ordered: {path}"
        )
    world_to_camera = np.repeat(np.eye(4, dtype=np.float64)[None], len(rows), axis=0)
    world_to_camera[:, :3, :3] = Rotation.from_rotvec(array[:, 1:4]).as_matrix()
    world_to_camera[:, :3, 3] = array[:, 4:7]
    camera_to_world = np.linalg.inv(world_to_camera)
    return (timestamps, camera_to_world.astype(np.float32))


def interpolate_arkit_poses(
    trajectory_timestamps: np.ndarray,
    camera_to_world: np.ndarray,
    frame_timestamps: np.ndarray,
    max_nearest_gap: float = 0.005,
) -> np.ndarray:
    source = np.asarray(trajectory_timestamps, dtype=np.float64)
    targets = np.asarray(frame_timestamps, dtype=np.float64)
    poses = np.asarray(camera_to_world, dtype=np.float64)
    if poses.shape != (len(source), 4, 4):
        raise ValueError("ARKit trajectory poses and timestamps disagree")
    if targets.ndim != 1 or not len(targets):
        raise ValueError("No ARKit frame timestamps were supplied")
    insertion = np.searchsorted(source, targets)
    left = np.clip(insertion - 1, 0, len(source) - 1)
    right = np.clip(insertion, 0, len(source) - 1)
    nearest_gap = np.minimum(
        np.abs(targets - source[left]), np.abs(source[right] - targets)
    )
    if np.max(nearest_gap) > max_nearest_gap:
        raise ValueError(
            "ARKit RGB/depth timestamp is not paired with the released trajectory"
        )
    interpolation_targets = np.clip(targets, source[0], source[-1])
    result = np.repeat(np.eye(4, dtype=np.float64)[None], len(targets), axis=0)
    result[:, :3, :3] = Slerp(source, Rotation.from_matrix(poses[:, :3, :3]))(
        interpolation_targets
    ).as_matrix()
    for axis in range(3):
        result[:, axis, 3] = np.interp(interpolation_targets, source, poses[:, axis, 3])
    return result.astype(np.float32)


def read_pincam(path: Path) -> tuple[tuple[int, int], np.ndarray]:
    values = np.loadtxt(path, dtype=np.float64)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError(f"Malformed ARKit pinhole calibration: {path}")
    width, height = (int(round(values[0])), int(round(values[1])))
    if width <= 0 or height <= 0 or values[2] <= 0 or (values[3] <= 0):
        raise ValueError(f"Invalid ARKit pinhole calibration: {path}")
    intrinsic = np.array(
        [[values[2], 0.0, values[4]], [0.0, values[3], values[5]], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    return ((width, height), intrinsic)


class ARKitScenesGeometryDataset(CameraOnlyDataset):

    def __init__(
        self,
        data_root,
        selection_manifest=None,
        verified_marker_root=None,
        require_verified_assets=True,
        max_cached_captures=32,
        **kwargs,
    ):
        kwargs.setdefault("shuffle", False)
        super().__init__(**kwargs)
        self.dataset_label = "ARKitScenes"
        self.data_root = Path(data_root)
        self.max_cached_captures = int(max_cached_captures)
        self._frame_cache = None
        if self.mode != "train":
            raise ValueError(
                "This installation contains the official ARKitScenes Training fold only"
            )
        if not self.data_root.is_dir():
            raise FileNotFoundError(self.data_root)
        captures = None
        manifest_path = Path(selection_manifest) if selection_manifest else None
        if manifest_path is not None:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("schema") != "real_geometry_install_plan_v1":
                raise ValueError("Wrong ARKitScenes frozen selection manifest")
            captures = [str(row["video_id"]) for row in manifest["ark_captures"]]
            if len(captures) != len(set(captures)):
                raise ValueError("Duplicate ARKitScenes capture in selection manifest")
            if verified_marker_root is None:
                verified_marker_root = manifest_path.parent / "verified_assets"
        if captures is None:
            captures = sorted(
                (path.name for path in self.data_root.iterdir() if path.is_dir())
            )
        marker_root = Path(verified_marker_root) if verified_marker_root else None
        records = []
        short_captures = []
        for capture in captures:
            frames = self.data_root / capture / f"{capture}_frames"
            trajectory = frames / "lowres_wide.traj"
            if not trajectory.is_file():
                if require_verified_assets:
                    raise FileNotFoundError(trajectory)
                continue
            frame_count = None
            if marker_root is not None:
                marker_path = marker_root / f"arkit_{capture}.json"
                if not marker_path.is_file():
                    if require_verified_assets:
                        raise FileNotFoundError(marker_path)
                    continue
                marker = json.loads(marker_path.read_text(encoding="utf-8"))
                retained = int(marker.get("file_count", 0))
                if retained < 4 or (retained - 1) % 3:
                    raise ValueError(
                        f"Invalid verified ARKitScenes asset count: {capture}"
                    )
                frame_count = (retained - 1) // 3
            if frame_count is None:
                frame_count = len(list((frames / "lowres_depth").glob("*.png")))
            if frame_count >= max(self.min_frames, int(self.frame_num)):
                records.append((capture, frame_count))
            else:
                short_captures.append((capture, frame_count))
        if not records:
            raise RuntimeError(
                "No selected ARKitScenes capture can supply the requested frames"
            )
        self.records = records
        self.short_captures = tuple(short_captures)
        print(
            f"[ARKitScenes] Found {len(records)}/{len(captures)} verified RGB-D training captures with at least {max(self.min_frames, int(self.frame_num))} frames in {self.data_root}",
            flush=True,
        )

    def __len__(self):
        return len(self.records)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_frame_cache"] = None
        return state

    def _load_frames(self, capture):
        if self._frame_cache is None:
            self._frame_cache = OrderedDict()
        if capture in self._frame_cache:
            frames = self._frame_cache.pop(capture)
            self._frame_cache[capture] = frames
            return frames
        root = self.data_root / capture / f"{capture}_frames"
        directories = {
            "image_path": root / "lowres_wide",
            "depth_path": root / "lowres_depth",
            "intrinsic_path": root / "lowres_wide_intrinsics",
        }
        maps = {
            key: {
                path.stem: path
                for path in directory.glob(
                    "*.png" if key != "intrinsic_path" else "*.pincam"
                )
            }
            for (key, directory) in directories.items()
        }
        stems = set(maps["image_path"])
        if not stems or any((set(values) != stems for values in maps.values())):
            raise ValueError(
                f"ARKitScenes RGB/depth/intrinsics are not one-to-one: {capture}"
            )
        ordered = sorted(stems, key=lambda stem: float(stem.rsplit("_", 1)[1]))
        frame_timestamps = np.asarray(
            [float(stem.rsplit("_", 1)[1]) for stem in ordered], dtype=np.float64
        )
        trajectory_timestamps, trajectory_poses = read_arkit_trajectory(
            root / "lowres_wide.traj"
        )
        poses = interpolate_arkit_poses(
            trajectory_timestamps, trajectory_poses, frame_timestamps
        )
        frames = []
        for stem, pose in zip(ordered, poses):
            source_size, intrinsic = read_pincam(maps["intrinsic_path"][stem])
            validate_opencv_camera(intrinsic, pose)
            frames.append(
                {
                    "image_path": maps["image_path"][stem],
                    "depth_path": maps["depth_path"][stem],
                    "intrinsic": intrinsic,
                    "camera_pose": pose,
                    "source_size": source_size,
                    "frame_id": stem,
                }
            )
        expected = dict(self.records)[capture]
        if len(frames) != expected:
            raise ValueError(
                f"Verified ARKitScenes frame count changed: {capture} ({len(frames)} != {expected})"
            )
        self._frame_cache[capture] = frames
        while len(self._frame_cache) > self.max_cached_captures:
            self._frame_cache.popitem(last=False)
        return frames

    def _make_geometry_view(self, record, resolution, rng, label):
        image_path = Path(record["image_path"])
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        if (width, height) != tuple(record["source_size"]):
            raise ValueError(
                f"ARKitScenes RGB and pinhole calibration size differ: {image_path}"
            )
        with Image.open(record["depth_path"]) as depth_image:
            depth_raw = np.asarray(depth_image)
        if depth_raw.shape != (height, width) or depth_raw.dtype != np.uint16:
            raise ValueError(f"Invalid ARKitScenes depth grid: {record['depth_path']}")
        depth = depth_raw.astype(np.float32) / 1000.0
        depth[~np.isfinite(depth) | (depth <= 0)] = 0.0
        if not np.any(depth > 0):
            raise ValueError(f"Empty ARKitScenes depth grid: {record['depth_path']}")
        intrinsic = np.asarray(record["intrinsic"], dtype=np.float32).copy()
        image, depth, intrinsic = self._crop_resize_if_necessary(
            image, depth, intrinsic, resolution, rng=rng, info=str(image_path)
        )
        return {
            "img": image,
            "depthmap": depth.astype(np.float32),
            "camera_pose": np.asarray(record["camera_pose"], dtype=np.float32).copy(),
            "camera_intrinsics": intrinsic.astype(np.float32),
            "has_geometry": True,
            "dataset": self.dataset_label,
            "label": label,
            "instance": str(record["frame_id"]),
        }

    def _get_views(self, index, resolution, rng):
        capture, _ = self.records[index]
        frames = self._load_frames(capture)
        indices = self._sample_indices(len(frames), rng)
        self.this_views_info = {"capture": capture, "indices": indices.tolist()}
        return [
            self._make_geometry_view(frames[int(i)], resolution, rng, capture)
            for i in indices
        ]


class ARKitScenesCameraDataset(ARKitScenesGeometryDataset):

    def _get_views(self, index, resolution, rng):
        capture, _ = self.records[index]
        frames = self._load_frames(capture)
        indices = self._sample_indices(len(frames), rng)
        self.this_views_info = {"capture": capture, "indices": indices.tolist()}
        return [
            self._make_camera_view(frames[int(i)], resolution, rng, capture)
            for i in indices
        ]
