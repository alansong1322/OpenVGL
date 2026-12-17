from pathlib import Path
import numpy as np
from PIL import Image
from scipy.io import loadmat
from datasets.base.base_dataset import BaseDataset


class EDENDataset(BaseDataset):

    def __init__(
        self,
        data_root,
        split_root=None,
        split_seed=42,
        test_fraction=0.1,
        weather_conditions=None,
        strides=(1, 2, 3, 4),
        max_depth=100.0,
        max_empty_depth_resamples=32,
        max_empty_record_resamples=32,
        verbose=False,
        **kwargs,
    ):
        kwargs.setdefault("shuffle", kwargs.get("mode", "train") == "train")
        super().__init__(**kwargs)
        self.dataset_label = "EDEN"
        self.data_root = Path(data_root)
        self.split_root = Path(split_root) if split_root else None
        self.split_seed = int(split_seed)
        self.test_fraction = float(test_fraction)
        self.weather_conditions = (
            None
            if weather_conditions is None
            else tuple((str(weather) for weather in weather_conditions))
        )
        self.strides = tuple((int(stride) for stride in strides))
        self.max_depth = float(max_depth)
        self.max_empty_depth_resamples = int(max_empty_depth_resamples)
        self.max_empty_record_resamples = int(max_empty_record_resamples)
        self.verbose = bool(verbose)
        if self.mode not in {"train", "test"}:
            raise ValueError(f"Unsupported mode: {self.mode!r}")
        if not self.data_root.is_dir():
            raise FileNotFoundError(self.data_root)
        if not self.strides or any((stride <= 0 for stride in self.strides)):
            raise ValueError(f"Invalid strides: {self.strides}")
        if self.max_empty_depth_resamples < 0:
            raise ValueError("max_empty_depth_resamples must be non-negative")
        if self.max_empty_record_resamples < 0:
            raise ValueError("max_empty_record_resamples must be non-negative")
        self.rgb_root = self.data_root / "RGB"
        self.depth_root = self.data_root / "Depth"
        self.camera_root = self.data_root / "cam_matrix"
        for path in (self.rgb_root, self.depth_root, self.camera_root):
            if not path.is_dir():
                raise FileNotFoundError(path)
        all_scenes = sorted(
            (path.name for path in self.camera_root.iterdir() if path.is_dir())
        )
        selected_scenes = self._select_scenes(all_scenes)
        records = []
        for scene_name in selected_scenes:
            camera_scene = self.camera_root / scene_name
            weather_names = sorted(
                (path.name for path in camera_scene.iterdir() if path.is_dir())
            )
            if self.weather_conditions is not None:
                weather_names = [
                    weather
                    for weather in weather_names
                    if weather in self.weather_conditions
                ]
            for weather in weather_names:
                camera_dir = camera_scene / weather
                rgb_dir = self.rgb_root / scene_name / weather
                depth_dir = self.depth_root / scene_name / weather
                if not rgb_dir.is_dir() or not depth_dir.is_dir():
                    if self.verbose:
                        print(
                            f"[EDEN] Skipping incomplete {scene_name}/{weather}",
                            flush=True,
                        )
                    continue
                frame_stems = []
                for camera_path in sorted(camera_dir.glob("A_*.mat")):
                    stem = camera_path.stem
                    image_path = rgb_dir / f"{stem}_L.png"
                    depth_path = depth_dir / f"{stem}_L.mat"
                    if image_path.is_file() and depth_path.is_file():
                        frame_stems.append(stem)
                    elif self.verbose:
                        print(f"[EDEN] Missing RGB/depth for {camera_path}", flush=True)
                if frame_stems:
                    records.append(
                        (
                            scene_name,
                            weather,
                            str(rgb_dir),
                            str(depth_dir),
                            str(camera_dir),
                            tuple(frame_stems),
                        )
                    )
        self.records = records
        self.sequences = [
            f"{scene_name}/{weather}" for (scene_name, weather, *_) in records
        ]
        self.num_imgs = {
            sequence: len(record[-1])
            for (sequence, record) in zip(self.sequences, records)
        }
        print(
            f"[EDEN] Found {len(records)} {self.mode} trajectories from {len(selected_scenes)} gardens in {self.data_root}",
            flush=True,
        )

    def _select_scenes(self, all_scenes):
        if not all_scenes:
            raise RuntimeError(f"No EDEN gardens found in {self.camera_root}")
        if self.split_root is not None:
            split_file = self.split_root / f"{self.mode}_scenes.txt"
            if not split_file.is_file():
                raise FileNotFoundError(split_file)
            requested = {
                line.strip()
                for line in split_file.read_text().splitlines()
                if line.strip()
            }
            missing = requested - set(all_scenes)
            if missing:
                raise KeyError(f"Missing EDEN gardens: {sorted(missing)[:5]}")
            return sorted(requested)
        if not 0.0 < self.test_fraction < 1.0:
            raise ValueError(f"Invalid test_fraction: {self.test_fraction}")
        shuffled = list(all_scenes)
        np.random.default_rng(self.split_seed).shuffle(shuffled)
        test_count = max(1, int(round(len(shuffled) * self.test_fraction)))
        test_scenes = set(shuffled[:test_count])
        if self.mode == "test":
            return sorted(test_scenes)
        return sorted(set(shuffled) - test_scenes)

    def __len__(self):
        return len(self.records)

    @staticmethod
    def _load_depth(path):
        contents = loadmat(path)
        if "Depth" not in contents:
            raise KeyError(f"{path}: missing Depth array")
        depth = np.asarray(contents["Depth"], dtype=np.float32).squeeze()
        if depth.ndim != 2:
            raise ValueError(f"{path}: expected HxW depth, got {depth.shape}")
        return depth

    @staticmethod
    def _load_camera(path):
        contents = loadmat(path)
        if "K_L" not in contents or "RT_L" not in contents:
            raise KeyError(f"{path}: missing K_L or RT_L")
        intrinsic = np.asarray(contents["K_L"], dtype=np.float32)
        world_to_camera = np.asarray(contents["RT_L"], dtype=np.float32)
        if intrinsic.shape != (3, 3) or world_to_camera.shape != (3, 4):
            raise ValueError(
                f"{path}: unexpected K/RT shapes {intrinsic.shape}, {world_to_camera.shape}"
            )
        rotation = world_to_camera[:, :3]
        translation = world_to_camera[:, 3]
        camera_pose = np.eye(4, dtype=np.float32)
        camera_pose[:3, :3] = rotation.T
        camera_pose[:3, 3] = -(rotation.T @ translation)
        return (intrinsic, camera_pose)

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

    def _make_geometry_view(
        self, scene_name, weather, rgb_dir, depth_dir, camera_dir, stem, resolution, rng
    ):
        image_path = rgb_dir / f"{stem}_L.png"
        depth_path = depth_dir / f"{stem}_L.mat"
        camera_path = camera_dir / f"{stem}.mat"
        with Image.open(image_path) as handle:
            image = handle.convert("RGB")
        depth = self._load_depth(depth_path)
        invalid = ~np.isfinite(depth) | (depth <= 0.0)
        if self.max_depth > 0.0:
            invalid |= depth > self.max_depth
        depth[invalid] = -1.0
        intrinsic, camera_pose = self._load_camera(camera_path)
        image, depth, intrinsic = self._crop_resize_if_necessary(
            image, depth, intrinsic, resolution, rng=rng, info=str(image_path)
        )
        return {
            "img": image,
            "depthmap": depth.astype(np.float32, copy=False),
            "camera_pose": camera_pose,
            "camera_intrinsics": intrinsic.astype(np.float32),
            "dataset": self.dataset_label,
            "label": f"{scene_name}/{weather}",
            "instance": stem,
        }

    def _get_views(self, index, resolution, rng):
        requested_scene, requested_weather, *_ = self.records[index]
        candidate_indices = [int(index)]
        alternative_count = min(self.max_empty_record_resamples, len(self.records) - 1)
        if alternative_count:
            alternatives = np.delete(
                np.arange(len(self.records), dtype=np.int64), int(index)
            )
            candidate_indices.extend(
                (
                    int(value)
                    for value in rng.choice(
                        alternatives, size=alternative_count, replace=False
                    )
                )
            )
        for record_attempt, candidate_index in enumerate(candidate_indices):
            scene_name, weather, rgb_dir, depth_dir, camera_dir, frame_stems = (
                self.records[candidate_index]
            )
            rgb_dir = Path(rgb_dir)
            depth_dir = Path(depth_dir)
            camera_dir = Path(camera_dir)
            depth_attempts = (
                1
                if int(self.frame_num) >= len(frame_stems)
                else self.max_empty_depth_resamples + 1
            )
            for depth_attempt in range(depth_attempts):
                local_indices = self._sample_indices(
                    len(frame_stems), int(self.frame_num), rng
                )
                self.this_views_info = {
                    "requested_scene": requested_scene,
                    "requested_weather": requested_weather,
                    "scene": scene_name,
                    "weather": weather,
                    "indices": local_indices,
                    "record_resample_attempt": record_attempt,
                    "depth_resample_attempt": depth_attempt,
                }
                views = []
                empty_depth = False
                for local_index in local_indices:
                    stem = frame_stems[local_index]
                    view = self._make_geometry_view(
                        scene_name,
                        weather,
                        rgb_dir,
                        depth_dir,
                        camera_dir,
                        stem,
                        resolution,
                        rng,
                    )
                    if not np.any(view["depthmap"] > 0.0):
                        empty_depth = True
                        break
                    views.append(view)
                if not empty_depth:
                    return views
        raise ValueError(
            f"{requested_scene}/{requested_weather}: no {self.frame_num}-view batch with nonempty EDEN depth across {len(candidate_indices)} verified trajectories"
        )
