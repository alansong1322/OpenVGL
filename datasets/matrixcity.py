import json
import math
import os
from pathlib import Path, PurePosixPath

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np
from PIL import Image
from datasets.base.base_dataset import BaseDataset
from datasets.base.camera_only_dataset import validate_opencv_camera

SMALL_INSTALLATION_SCHEMA = "matrixcity_small_train_installation_v1"
BIG_INSTALLATION_SCHEMA = "matrixcity_big_expansion_installation_v1"
FILL_INSTALLATION_SCHEMA = "matrixcity_storage_fill_installation_v1"


def verified_training_trajectories(data_root, cities):
    data_root = Path(data_root)
    cities = {str(value) for value in cities}
    allowed = set()
    revisions = set()

    def read_manifest(filename, schema, required):
        path = data_root / filename
        if not path.is_file():
            if required:
                raise FileNotFoundError(path)
            return None
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("schema") != schema:
            raise ValueError(f"Wrong MatrixCity installation schema: {path}")
        if value.get("test_split_included") is not False:
            raise ValueError(f"MatrixCity manifest is not training-only: {path}")
        revision = str(value.get("source_revision", ""))
        if len(revision) != 40 or any(
            (character not in "0123456789abcdef" for character in revision)
        ):
            raise ValueError(f"MatrixCity manifest is not pinned: {path}")
        revisions.add(revision)
        return value

    def add_records(city, manifest):
        records = manifest.get("records", [])
        if manifest.get("complete") is not True:
            raise ValueError("Incomplete MatrixCity installation manifest")
        if int(manifest.get("trajectory_count", -1)) != len(records):
            raise ValueError("MatrixCity trajectory inventory mismatch")
        for record in records:
            parts = str(record.get("key", "")).split("/")
            if len(parts) != 2 or not all(parts):
                raise ValueError("Malformed MatrixCity trajectory key")
            allowed.add((city, parts[0], parts[1]))

    if "small_city" in cities:
        add_records(
            "small_city",
            read_manifest(
                "installation.json", SMALL_INSTALLATION_SCHEMA, required=True
            ),
        )
    if "big_city" in cities:
        add_records(
            "big_city",
            read_manifest(
                "big_expansion_installation.json",
                BIG_INSTALLATION_SCHEMA,
                required=True,
            ),
        )
        fill = read_manifest(
            "fill_installation.json", FILL_INSTALLATION_SCHEMA, required=False
        )
        if fill is not None:
            parts = str(fill.get("key", "")).split("/")
            if len(parts) != 2 or int(fill.get("selected_frame_count", 0)) < 24:
                raise ValueError("Malformed MatrixCity storage-fill manifest")
            allowed.add(("big_city", parts[0], parts[1]))
    if len(revisions) > 1:
        raise ValueError("MatrixCity installers used different source revisions")
    if not allowed:
        raise RuntimeError("No verified MatrixCity training trajectories")
    return frozenset(allowed)


class MatrixCityDataset(BaseDataset):

    def __init__(
        self,
        data_root,
        extracted_root=None,
        pose_root=None,
        cities=("small_city", "big_city"),
        view_types=("aerial", "street"),
        strides=(1, 2, 4, 8),
        chunk_size=None,
        min_frames=24,
        max_depth=100.0,
        max_empty_depth_resamples=32,
        verbose=False,
        require_installation_manifests=True,
        **kwargs,
    ):
        kwargs.setdefault("shuffle", kwargs.get("mode", "train") == "train")
        super().__init__(**kwargs)
        self.dataset_label = "MatrixCity"
        self.data_root = Path(data_root)
        self.extracted_root = (
            Path(extracted_root) if extracted_root else self.data_root / "extracted_v1"
        )
        if not self.extracted_root.is_dir():
            self.extracted_root = self.data_root / "extracted"
        self.pose_root = Path(pose_root) if pose_root else self.data_root / "raw"
        self.cities = tuple((str(city) for city in cities))
        self.view_types = tuple((str(view_type) for view_type in view_types))
        self.strides = tuple((int(stride) for stride in strides))
        self.chunk_size = None if chunk_size is None else int(chunk_size)
        self.min_frames = int(min_frames)
        self.max_depth = float(max_depth)
        self.max_empty_depth_resamples = int(max_empty_depth_resamples)
        self.verbose = bool(verbose)
        self.require_installation_manifests = bool(require_installation_manifests)
        if self.mode not in {"train", "test"}:
            raise ValueError(f"Unsupported mode: {self.mode!r}")
        if not self.extracted_root.is_dir():
            raise FileNotFoundError(self.extracted_root)
        if not self.pose_root.is_dir():
            raise FileNotFoundError(self.pose_root)
        if not self.strides or any((stride <= 0 for stride in self.strides)):
            raise ValueError(f"Invalid strides: {self.strides}")
        if self.min_frames <= 0:
            raise ValueError(f"Invalid min_frames: {self.min_frames}")
        if self.max_empty_depth_resamples < 0:
            raise ValueError("max_empty_depth_resamples must be non-negative")
        if self.chunk_size is not None and self.chunk_size < self.min_frames:
            raise ValueError(
                f"chunk_size={self.chunk_size} is smaller than min_frames={self.min_frames}"
            )
        verified = None
        if self.mode == "train" and self.require_installation_manifests:
            verified = verified_training_trajectories(self.data_root, self.cities)
        groups = {}
        json_paths = sorted(
            (
                path
                for path in self.pose_root.rglob("*.json")
                if "origin" not in path.stem.lower()
                and path.stem.lower()
                in {"transforms", "transforms_train", "transforms_test"}
            )
        )
        for json_path in json_paths:
            relative = json_path.relative_to(self.pose_root)
            city = next((part for part in relative.parts if part in self.cities), None)
            view_type = next(
                (part for part in relative.parts if part in self.view_types), None
            )
            split = self._infer_split(relative, json_path.stem)
            if city is None or view_type is None or split != self.mode:
                continue
            with json_path.open(encoding="utf-8") as handle:
                metadata = json.load(handle)
            frames = metadata.get("frames", [])
            if not frames:
                continue
            default_trajectory = self._default_trajectory(relative)
            for frame in frames:
                trajectory, stem = self._trajectory_and_stem(frame, default_trajectory)
                if trajectory is None or stem is None:
                    if self.verbose:
                        print(
                            f"[MatrixCity] Cannot place frame in {json_path}",
                            flush=True,
                        )
                    continue
                if (
                    verified is not None
                    and (city, view_type, trajectory) not in verified
                ):
                    continue
                matrix_key = "rot_mat" if "rot_mat" in frame else "transform_matrix"
                if matrix_key not in frame:
                    continue
                key = (city, view_type, split, trajectory)
                group = groups.setdefault(
                    key,
                    {
                        "camera_angle_x": metadata.get("camera_angle_x"),
                        "fl_x": metadata.get("fl_x"),
                        "fl_y": metadata.get("fl_y"),
                        "cx": metadata.get("cx"),
                        "cy": metadata.get("cy"),
                        "w": metadata.get("w"),
                        "h": metadata.get("h"),
                        "frames": {},
                    },
                )
                group["frames"][stem] = (
                    matrix_key,
                    np.asarray(frame[matrix_key], dtype=np.float64),
                )
        records = []
        for key, group in sorted(groups.items()):
            city, view_type, split, trajectory = key
            rgb_dir = self._find_rgb_dir(city, view_type, split, trajectory)
            depth_dir, float_depth = self._find_depth_dir(
                city, view_type, split, trajectory
            )
            if rgb_dir is None or depth_dir is None:
                if self.verbose:
                    print(
                        f"[MatrixCity] Missing RGB/depth directory for {key}",
                        flush=True,
                    )
                continue
            frame_stems = tuple(
                (
                    stem
                    for stem in sorted(group["frames"], key=self._frame_sort_key)
                    if (rgb_dir / f"{stem}.png").is_file()
                    and (depth_dir / f"{stem}.exr").is_file()
                )
            )
            if not frame_stems:
                continue
            if len(frame_stems) < self.min_frames:
                continue
            pose_kinds = tuple((group["frames"][stem][0] for stem in frame_stems))
            poses = np.stack([group["frames"][stem][1] for stem in frame_stems])
            for start, end in self._chunk_bounds(len(frame_stems)):
                chunk_name = trajectory
                if self.chunk_size is not None:
                    chunk_name = f"{trajectory}/chunk_{start:06d}_{end - 1:06d}"
                records.append(
                    {
                        "city": city,
                        "view_type": view_type,
                        "split": split,
                        "trajectory": chunk_name,
                        "rgb_dir": str(rgb_dir),
                        "depth_dir": str(depth_dir),
                        "float_depth": float_depth,
                        "frame_stems": frame_stems[start:end],
                        "pose_kinds": pose_kinds[start:end],
                        "poses": poses[start:end],
                        "camera_angle_x": group["camera_angle_x"],
                        "fl_x": group["fl_x"],
                        "fl_y": group["fl_y"],
                        "cx": group["cx"],
                        "cy": group["cy"],
                        "w": group["w"],
                        "h": group["h"],
                    }
                )
        self.records = records
        if not self.records:
            raise RuntimeError("No verified MatrixCity trajectories were loadable")
        self.sequences = [
            "/".join(
                (
                    record["city"],
                    record["view_type"],
                    record["split"],
                    record["trajectory"],
                )
            )
            for record in records
        ]
        self.num_imgs = {
            sequence: len(record["frame_stems"])
            for (sequence, record) in zip(self.sequences, records)
        }
        print(
            f"[MatrixCity] Found {len(records)} {self.mode} trajectories in {self.extracted_root}",
            flush=True,
        )

    def _chunk_bounds(self, frame_count):
        if self.chunk_size is None:
            return ((0, frame_count),)
        bounds = [
            [start, min(start + self.chunk_size, frame_count)]
            for start in range(0, frame_count, self.chunk_size)
        ]
        if len(bounds) > 1 and bounds[-1][1] - bounds[-1][0] < self.min_frames:
            bounds[-2][1] = frame_count
            bounds.pop()
        return tuple(((start, end) for (start, end) in bounds))

    @staticmethod
    def _frame_sort_key(stem):
        stem = str(stem)
        if stem.isdecimal():
            return (0, int(stem), stem)
        return (1, stem)

    @staticmethod
    def _infer_split(relative, stem):
        lowered = [part.lower() for part in relative.parts]
        if "test" in lowered or stem.lower().endswith("_test"):
            return "test"
        if "train" in lowered or stem.lower().endswith("_train"):
            return "train"
        return None

    @staticmethod
    def _default_trajectory(relative):
        generic = {
            "small_city",
            "big_city",
            "aerial",
            "street",
            "train",
            "test",
            "pose",
        }
        for part in reversed(relative.parent.parts):
            if part.lower() not in generic:
                return part
        return None

    @staticmethod
    def _trajectory_and_stem(frame, default_trajectory):
        if "frame_index" in frame:
            stem = f"{int(frame['frame_index']):04d}"
        elif frame.get("file_path"):
            stem = PurePosixPath(str(frame["file_path"])).stem
        else:
            return (None, None)
        trajectory = default_trajectory
        file_path = frame.get("file_path")
        if file_path:
            cleaned = [
                part
                for part in PurePosixPath(str(file_path).replace("\\", "/")).parts
                if part not in {"", ".", "..", "train", "test"}
            ]
            if len(cleaned) >= 2:
                trajectory = cleaned[-2]
        return (trajectory, stem)

    def _find_rgb_dir(self, city, view_type, split, trajectory):
        candidates = (
            self.extracted_root / city / view_type / split / trajectory,
            self.extracted_root / city / view_type / trajectory / split,
            self.extracted_root / city / view_type / trajectory,
            self.extracted_root / trajectory,
        )
        return next((path for path in candidates if path.is_dir()), None)

    def _find_depth_dir(self, city, view_type, split, trajectory):
        if view_type == "aerial":
            depth_city = f"{city}_depth_float32"
            float_depth = True
        else:
            depth_city = f"{city}_depth"
            float_depth = False
        names = (f"{trajectory}_depth", trajectory)
        candidates = []
        for name in names:
            candidates.extend(
                (
                    self.extracted_root / depth_city / view_type / split / name,
                    self.extracted_root / depth_city / view_type / name / split,
                    self.extracted_root / depth_city / view_type / name,
                    self.extracted_root / name,
                )
            )
        path = next((candidate for candidate in candidates if candidate.is_dir()), None)
        return (path, float_depth)

    def __len__(self):
        return len(self.records)

    @staticmethod
    def _load_depth(path, float_depth):
        depth = cv2.imread(str(path), cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
        if depth is None:
            raise RuntimeError(f"Could not decode MatrixCity depth {path}")
        if depth.ndim == 3:
            depth = depth[..., 0]
        depth = depth.astype(np.float32, copy=False)
        invalid = ~np.isfinite(depth) | (depth <= 0.0)
        if not float_depth:
            invalid |= depth >= 65504.0
        depth = depth / 10000.0
        depth[invalid] = -1.0
        return depth

    @staticmethod
    def _camera_pose(matrix, kind):
        matrix = np.asarray(matrix, dtype=np.float64).copy()
        if matrix.shape != (4, 4):
            raise ValueError(f"Expected a 4x4 MatrixCity pose, got {matrix.shape}")
        if kind == "rot_mat":
            matrix[:3, :3] *= 100.0
            matrix[:3, 3] /= 100.0
        opencv_to_nerf = np.diag((1.0, -1.0, -1.0, 1.0))
        return (matrix @ opencv_to_nerf).astype(np.float32)

    @staticmethod
    def _intrinsics(record, width, height):
        if record["fl_x"] is not None:
            source_width = float(record["w"] or width)
            source_height = float(record["h"] or height)
            scale_x = width / source_width
            scale_y = height / source_height
            fx = float(record["fl_x"]) * scale_x
            fy = float(record["fl_y"] or record["fl_x"]) * scale_y
            cx = (
                float(record["cx"] if record["cx"] is not None else source_width / 2)
                * scale_x
            )
            cy = (
                float(record["cy"] if record["cy"] is not None else source_height / 2)
                * scale_y
            )
        else:
            angle_x = record["camera_angle_x"]
            if angle_x is None:
                raise KeyError("MatrixCity metadata lacks camera_angle_x/fl_x")
            fx = 0.5 * width / math.tan(0.5 * float(angle_x))
            fy = fx
            cx = width / 2.0
            cy = height / 2.0
        return np.array(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32
        )

    def _sample_indices(self, frame_count, sample_count, rng):
        if sample_count > frame_count:
            return np.sort(
                rng.choice(frame_count, size=sample_count, replace=True)
            ).tolist()
        viable_strides = [
            stride
            for stride in self.strides
            if stride * (sample_count - 1) < frame_count
        ]
        if viable_strides:
            stride = int(rng.choice(viable_strides))
            maximum_start = frame_count - 1 - stride * (sample_count - 1)
            start = int(rng.integers(0, maximum_start + 1))
            return (start + stride * np.arange(sample_count)).tolist()
        return np.sort(
            rng.choice(frame_count, size=sample_count, replace=False)
        ).tolist()

    def _get_views(self, index, resolution, rng):
        record = self.records[index]
        label = "/".join(
            (record["city"], record["view_type"], record["split"], record["trajectory"])
        )
        rgb_dir = Path(record["rgb_dir"])
        depth_dir = Path(record["depth_dir"])
        for attempt in range(self.max_empty_depth_resamples + 1):
            local_indices = self._sample_indices(
                len(record["frame_stems"]), int(self.frame_num), rng
            )
            self.this_views_info = {
                "sequence": label,
                "indices": local_indices,
                "depth_resample_attempt": attempt,
            }
            views = []
            empty_depth = False
            for local_index in local_indices:
                stem = record["frame_stems"][local_index]
                image_path = rgb_dir / f"{stem}.png"
                depth_path = depth_dir / f"{stem}.exr"
                with Image.open(image_path) as handle:
                    image = handle.convert("RGB")
                depth = self._load_depth(depth_path, record["float_depth"])
                if self.max_depth > 0.0:
                    depth[depth > self.max_depth] = -1.0
                intrinsic = self._intrinsics(record, *image.size)
                camera_pose = self._camera_pose(
                    record["poses"][local_index], record["pose_kinds"][local_index]
                )
                validate_opencv_camera(intrinsic, camera_pose)
                image, depth, intrinsic = self._crop_resize_if_necessary(
                    image, depth, intrinsic, resolution, rng=rng, info=str(image_path)
                )
                if not np.any(depth > 0.0):
                    empty_depth = True
                    break
                views.append(
                    {
                        "img": image,
                        "depthmap": depth.astype(np.float32, copy=False),
                        "camera_pose": camera_pose,
                        "camera_intrinsics": intrinsic.astype(np.float32),
                        "has_geometry": True,
                        "dataset": self.dataset_label,
                        "label": label,
                        "instance": stem,
                    }
                )
            if not empty_depth:
                return views
        raise ValueError(
            f"{label}: no {self.frame_num}-view window with nonempty depth after {self.max_empty_depth_resamples + 1} attempts"
        )
