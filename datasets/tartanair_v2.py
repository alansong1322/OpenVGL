from collections import OrderedDict
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from datasets.base.base_dataset import BaseDataset


class TartanAirV2Dataset(BaseDataset):

    def __init__(
        self,
        data_root,
        split_root=None,
        camera_name="lcam_front",
        split_seed=42,
        test_fraction=0.1,
        strides=(1, 2, 4, 8),
        max_depth=80.0,
        max_cached_trajectories=64,
        max_empty_depth_resamples=32,
        verbose=False,
        **kwargs,
    ):
        kwargs.setdefault("shuffle", kwargs.get("mode", "train") == "train")
        super().__init__(**kwargs)
        self.dataset_label = "TartanAirV2"
        self.data_root = Path(data_root)
        self.split_root = Path(split_root) if split_root else None
        self.camera_name = str(camera_name)
        self.split_seed = int(split_seed)
        self.test_fraction = float(test_fraction)
        self.strides = tuple((int(stride) for stride in strides))
        self.max_depth = float(max_depth)
        self.max_cached_trajectories = int(max_cached_trajectories)
        self.max_empty_depth_resamples = int(max_empty_depth_resamples)
        self.verbose = bool(verbose)
        self._pose_cache = None
        if self.mode not in {"train", "test"}:
            raise ValueError(f"Unsupported mode: {self.mode!r}")
        if not self.data_root.is_dir():
            raise FileNotFoundError(self.data_root)
        if not self.strides or any((stride <= 0 for stride in self.strides)):
            raise ValueError(f"Invalid strides: {self.strides}")
        if self.max_empty_depth_resamples < 0:
            raise ValueError("max_empty_depth_resamples must be non-negative")
        all_environments = sorted(
            (path.name for path in self.data_root.iterdir() if path.is_dir())
        )
        selected_environments = self._select_environments(all_environments)
        records = []
        for environment in selected_environments:
            environment_dir = self.data_root / environment
            for difficulty_dir in sorted(environment_dir.glob("Data_*")):
                if not difficulty_dir.is_dir():
                    continue
                for trajectory_dir in sorted(difficulty_dir.glob("P*")):
                    if not trajectory_dir.is_dir():
                        continue
                    rgb_dir = trajectory_dir / f"image_{self.camera_name}"
                    depth_dir = trajectory_dir / f"depth_{self.camera_name}"
                    pose_path = trajectory_dir / f"pose_{self.camera_name}.txt"
                    if (
                        not rgb_dir.is_dir()
                        or not depth_dir.is_dir()
                        or (not pose_path.is_file())
                    ):
                        if self.verbose:
                            print(
                                f"[TartanAirV2] Skipping incomplete {trajectory_dir}",
                                flush=True,
                            )
                        continue
                    pose_count = self._count_nonempty_lines(pose_path)
                    if pose_count <= 0:
                        continue
                    first_frame = 0
                    last_frame = pose_count - 1
                    for frame_id in (first_frame, last_frame):
                        image_path = rgb_dir / f"{frame_id:06d}_{self.camera_name}.png"
                        depth_path = (
                            depth_dir / f"{frame_id:06d}_{self.camera_name}_depth.png"
                        )
                        if not image_path.is_file():
                            raise FileNotFoundError(image_path)
                        if not depth_path.is_file():
                            raise FileNotFoundError(depth_path)
                    records.append(
                        (
                            environment,
                            difficulty_dir.name,
                            trajectory_dir.name,
                            str(trajectory_dir),
                            str(pose_path),
                            first_frame,
                            pose_count,
                        )
                    )
        self.records = records
        self.sequences = [
            f"{environment}/{difficulty}/{trajectory}"
            for (environment, difficulty, trajectory, *_) in records
        ]
        self.num_imgs = {
            sequence: record[-1] for (sequence, record) in zip(self.sequences, records)
        }
        print(
            f"[TartanAirV2] Found {len(records)} {self.mode} trajectories from {len(selected_environments)} environments in {self.data_root}",
            flush=True,
        )

    def _select_environments(self, all_environments):
        if not all_environments:
            raise RuntimeError(
                f"No TartanAir V2 environments found in {self.data_root}"
            )
        if self.split_root is not None:
            split_file = self.split_root / f"{self.mode}_environments.txt"
            if not split_file.is_file():
                raise FileNotFoundError(split_file)
            requested = {
                line.strip()
                for line in split_file.read_text().splitlines()
                if line.strip()
            }
            missing = requested - set(all_environments)
            if missing:
                raise KeyError(
                    f"Missing TartanAir V2 environments: {sorted(missing)[:5]}"
                )
            return sorted(requested)
        if not 0.0 < self.test_fraction < 1.0:
            raise ValueError(f"Invalid test_fraction: {self.test_fraction}")
        shuffled = list(all_environments)
        np.random.default_rng(self.split_seed).shuffle(shuffled)
        test_count = max(1, int(round(len(shuffled) * self.test_fraction)))
        test_environments = set(shuffled[:test_count])
        if self.mode == "test":
            return sorted(test_environments)
        return sorted(set(shuffled) - test_environments)

    def __len__(self):
        return len(self.records)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_pose_cache"] = None
        return state

    def _load_poses(self, pose_path):
        if self._pose_cache is None:
            self._pose_cache = OrderedDict()
        if pose_path in self._pose_cache:
            poses = self._pose_cache.pop(pose_path)
            self._pose_cache[pose_path] = poses
            return poses
        poses = np.loadtxt(pose_path, dtype=np.float64)
        poses = np.atleast_2d(poses)
        if poses.shape[1] != 7:
            raise ValueError(f"{pose_path}: expected Nx7 poses, got {poses.shape}")
        self._pose_cache[pose_path] = poses
        while len(self._pose_cache) > self.max_cached_trajectories:
            self._pose_cache.popitem(last=False)
        return poses

    @staticmethod
    def _count_nonempty_lines(path):
        with path.open(encoding="utf-8") as handle:
            return sum((bool(line.strip()) for line in handle))

    @staticmethod
    def _decode_depth(path):
        encoded = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if encoded is None:
            raise FileNotFoundError(path)
        if encoded.dtype != np.uint8 or encoded.ndim != 3 or encoded.shape[2] != 4:
            raise ValueError(
                f"{path}: expected an HxWx4 uint8 packed depth image, got {encoded.shape} {encoded.dtype}"
            )
        encoded = np.ascontiguousarray(encoded)
        return np.squeeze(encoded.view("<f4"), axis=-1).copy()

    @staticmethod
    def _quaternion_to_matrix(quaternion_xyzw):
        x, y, z, w = np.asarray(quaternion_xyzw, dtype=np.float64)
        norm = np.linalg.norm((x, y, z, w))
        if not np.isfinite(norm) or norm <= 0.0:
            raise ValueError(f"Invalid quaternion: {quaternion_xyzw}")
        x, y, z, w = np.asarray((x, y, z, w)) / norm
        return np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ],
            dtype=np.float64,
        )

    @classmethod
    def _camera_pose_from_row(cls, row):
        opencv_to_ned = np.array(
            [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
        )
        world_from_ned = cls._quaternion_to_matrix(row[3:7])
        camera_pose = np.eye(4, dtype=np.float32)
        camera_pose[:3, :3] = (world_from_ned @ opencv_to_ned).astype(np.float32)
        camera_pose[:3, 3] = np.asarray(row[:3], dtype=np.float32)
        return camera_pose

    @staticmethod
    def _intrinsics(width, height):
        focal = width / 2.0
        return np.array(
            [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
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
        (
            environment,
            difficulty,
            trajectory,
            trajectory_path,
            pose_path,
            first_frame,
            frame_count,
        ) = record
        poses = self._load_poses(pose_path)
        trajectory_dir = Path(trajectory_path)
        rgb_dir = trajectory_dir / f"image_{self.camera_name}"
        depth_dir = trajectory_dir / f"depth_{self.camera_name}"
        for attempt in range(self.max_empty_depth_resamples + 1):
            local_indices = self._sample_indices(frame_count, int(self.frame_num), rng)
            self.this_views_info = {
                "environment": environment,
                "difficulty": difficulty,
                "trajectory": trajectory,
                "indices": local_indices,
                "depth_resample_attempt": attempt,
            }
            views = []
            empty_depth = False
            for local_index in local_indices:
                frame_id = first_frame + local_index
                image_path = rgb_dir / f"{frame_id:06d}_{self.camera_name}.png"
                depth_path = depth_dir / f"{frame_id:06d}_{self.camera_name}_depth.png"
                with Image.open(image_path) as handle:
                    image = handle.convert("RGB")
                depth = self._decode_depth(depth_path).astype(np.float32, copy=False)
                invalid = (
                    ~np.isfinite(depth) | (depth <= 0.0) | (depth > self.max_depth)
                )
                depth[invalid] = -1.0
                intrinsic = self._intrinsics(*image.size)
                camera_pose = self._camera_pose_from_row(poses[frame_id])
                image, depth, intrinsic = self._crop_resize_if_necessary(
                    image, depth, intrinsic, resolution, rng=rng, info=str(image_path)
                )
                if not np.any(depth > 0.0):
                    empty_depth = True
                    break
                views.append(
                    {
                        "img": image,
                        "depthmap": depth,
                        "camera_pose": camera_pose,
                        "camera_intrinsics": intrinsic.astype(np.float32),
                        "dataset": self.dataset_label,
                        "label": f"{environment}/{difficulty}/{trajectory}",
                        "instance": str(frame_id),
                    }
                )
            if not empty_depth:
                return views
        raise ValueError(
            f"{environment}/{difficulty}/{trajectory}: no {self.frame_num}-view window with nonempty depth after {self.max_empty_depth_resamples + 1} attempts"
        )
