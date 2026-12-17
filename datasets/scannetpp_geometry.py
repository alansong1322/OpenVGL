from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from PIL import Image
from datasets.base.camera_only_dataset import validate_opencv_camera
from datasets.scannetpp_camera import ScanNetPPCameraDataset


def quaternion_rotation(qw, qx, qy, qz):
    quaternion = np.asarray([qw, qx, qy, qz], dtype=np.float64)
    norm = np.linalg.norm(quaternion)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("Malformed COLMAP quaternion")
    w, x, y, z = quaternion / norm
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def read_colmap_c2w(path: Path, image_names) -> dict[str, np.ndarray]:
    wanted = set(image_names)
    result = {}
    expect_image = True
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            if not expect_image:
                expect_image = True
                continue
            expect_image = False
            fields = line.split()
            if len(fields) != 10:
                raise ValueError(f"Malformed COLMAP images.txt record in {path}")
            name = fields[9]
            if name not in wanted:
                continue
            world_to_camera = np.eye(4, dtype=np.float64)
            world_to_camera[:3, :3] = quaternion_rotation(
                *(float(value) for value in fields[1:5])
            )
            world_to_camera[:3, 3] = [float(value) for value in fields[5:8]]
            pose = np.linalg.inv(world_to_camera).astype(np.float32)
            result[name] = pose
    missing = wanted - result.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} official ScanNet++ COLMAP poses")
    return result


class ScanNetPPGeometryDataset(ScanNetPPCameraDataset):

    def __init__(
        self,
        render_marker_root,
        require_render_complete=True,
        max_empty_depth_resamples=32,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.dataset_label = "ScanNet++Geometry"
        self.render_marker_root = Path(render_marker_root)
        self.require_render_complete = bool(require_render_complete)
        self.max_empty_depth_resamples = int(max_empty_depth_resamples)
        if self.max_empty_depth_resamples < 0:
            raise ValueError("max_empty_depth_resamples must be non-negative")
        filtered = []
        for record in self.records:
            scene, _, _, _, frame_count = record
            marker_path = self.render_marker_root / f"{scene}.json"
            if not marker_path.is_file():
                if self.require_render_complete:
                    raise FileNotFoundError(marker_path)
                continue
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            expected = {
                "schema": "scannetpp_training_depth_scene_v1",
                "scene": scene,
                "frame_count": frame_count,
                "width": 768,
                "height": 512,
                "unit": "millimetres",
                "quantity": "camera_z",
            }
            if any((marker.get(key) != value for (key, value) in expected.items())):
                raise ValueError(f"ScanNet++ render marker mismatch: {scene}")
            excluded = marker.get("excluded_frames", [])
            if not isinstance(excluded, list):
                raise ValueError(f"Malformed ScanNet++ exclusions: {scene}")
            excluded_stems = []
            for item in excluded:
                if (
                    not isinstance(item, dict)
                    or item.get("reason") != "empty_rendered_depth"
                ):
                    raise ValueError(f"Malformed ScanNet++ exclusion: {scene}")
                stem = str(item.get("stem", ""))
                if not stem or Path(stem).name != stem:
                    raise ValueError(f"Unsafe ScanNet++ excluded frame: {scene}")
                excluded_stems.append(stem)
            if len(excluded_stems) != len(set(excluded_stems)):
                raise ValueError(f"Duplicate ScanNet++ excluded frame: {scene}")
            valid_frame_count = int(marker.get("valid_frame_count", frame_count))
            if valid_frame_count + len(excluded_stems) != frame_count:
                raise ValueError(f"ScanNet++ exclusion count mismatch: {scene}")
            if (
                int(marker.get("rendered", 0)) + int(marker.get("reused", 0))
                != valid_frame_count
            ):
                raise ValueError(f"Incomplete ScanNet++ render marker: {scene}")
            if valid_frame_count < max(self.min_frames, int(self.frame_num)):
                raise ValueError(f"Too few valid ScanNet++ rendered frames: {scene}")
            allowed = tuple(
                (
                    name
                    for name in record[3]
                    if Path(name).stem not in set(excluded_stems)
                )
            )
            if len(allowed) != valid_frame_count:
                raise ValueError(f"ScanNet++ marker/frame-list mismatch: {scene}")
            filtered.append(
                (record[0], record[1], record[2], allowed, valid_frame_count)
            )
        if self.require_render_complete and len(filtered) != len(self.records):
            raise RuntimeError("ScanNet++ depth rendering is not complete")
        self.records = filtered
        self._frame_cache = None
        print(
            f"[ScanNet++Geometry] Found {len(filtered)} fully rendered {self.mode} scenes",
            flush=True,
        )

    def _load_frames(self, record):
        frames = super()._load_frames(record)
        scene = record[0]
        dslr = self.data_root / "data" / scene / "dslr"
        poses = read_colmap_c2w(
            dslr / "colmap" / "images.txt",
            [Path(frame["image_path"]).name for frame in frames],
        )
        enriched = []
        for frame in frames:
            name = Path(frame["image_path"]).name
            value = dict(frame)
            value["camera_pose"] = poses[name]
            value["depth_path"] = (
                dslr / "rendered_depth_768x512" / f"{Path(name).stem}.png"
            )
            validate_opencv_camera(value["intrinsic"], value["camera_pose"])
            enriched.append(value)
        if self._frame_cache is not None:
            self._frame_cache[scene] = enriched
        return enriched

    def _make_geometry_view(self, record, resolution, rng, label):
        image_path = Path(record["image_path"])
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        source_width, source_height = record["source_size"]
        if (width, height) != (source_width, source_height):
            raise ValueError(f"ScanNet++ RGB and calibration size differ: {image_path}")
        with Image.open(record["depth_path"]) as depth_image:
            depth_raw = np.asarray(depth_image)
        depth_height, depth_width = depth_raw.shape
        if (depth_width, depth_height) != (768, 512) or depth_raw.dtype != np.uint16:
            raise ValueError(
                f"Invalid ScanNet++ rendered depth: {record['depth_path']}"
            )
        scale_x = depth_width / float(source_width)
        scale_y = depth_height / float(source_height)
        if not np.isclose(scale_x, scale_y, rtol=0, atol=1e-09):
            raise ValueError(f"ScanNet++ RGB/depth aspect mismatch: {image_path}")
        image = image.resize((depth_width, depth_height), Image.Resampling.LANCZOS)
        depth = depth_raw.astype(np.float32) / 1000.0
        depth[~np.isfinite(depth) | (depth <= 0)] = 0.0
        if not np.any(depth > 0):
            raise ValueError(f"Empty ScanNet++ rendered depth: {record['depth_path']}")
        intrinsic = np.asarray(record["intrinsic"], dtype=np.float32).copy()
        intrinsic[0] *= scale_x
        intrinsic[1] *= scale_y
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
        record = self.records[index]
        scene = record[0]
        frames = self._load_frames(record)
        for attempt in range(self.max_empty_depth_resamples + 1):
            indices = self._sample_indices(len(frames), rng)
            self.this_views_info = {
                "scene": scene,
                "indices": indices.tolist(),
                "depth_resample_attempt": attempt,
            }
            views = []
            empty_depth = False
            for frame_index in indices:
                view = self._make_geometry_view(
                    frames[int(frame_index)], resolution, rng, scene
                )
                if not np.any(view["depthmap"] > 0.0):
                    empty_depth = True
                    break
                views.append(view)
            if not empty_depth:
                return views
        raise ValueError(
            f"{scene}: no {self.frame_num}-view window with nonempty rendered depth after {self.max_empty_depth_resamples + 1} attempts"
        )
