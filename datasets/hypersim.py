import csv
from collections import OrderedDict, defaultdict
from pathlib import Path
import h5py
import numpy as np
from PIL import Image
from datasets.base.base_dataset import BaseDataset


class HyperSimDataset(BaseDataset):

    def __init__(
        self,
        data_root,
        split_csv,
        camera_parameters_csv,
        partition=None,
        strides=(1, 2, 3, 4),
        max_cached_scenes=8,
        max_cached_trajectories=32,
        max_empty_depth_resamples=32,
        **kwargs,
    ):
        kwargs.setdefault("shuffle", kwargs.get("mode", "train") == "train")
        super().__init__(**kwargs)
        self.dataset_label = "Hypersim"
        self.data_root = Path(data_root)
        self.split_csv = Path(split_csv)
        self.camera_parameters_csv = Path(camera_parameters_csv)
        self.partition = partition or ("train" if self.mode == "train" else "test")
        self.strides = tuple((int(value) for value in strides))
        self.max_cached_scenes = int(max_cached_scenes)
        self.max_cached_trajectories = int(max_cached_trajectories)
        self.max_empty_depth_resamples = int(max_empty_depth_resamples)
        if self.max_empty_depth_resamples < 0:
            raise ValueError("max_empty_depth_resamples must be non-negative")
        self._scene_cache = None
        self._trajectory_cache = None
        if self.partition not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported partition: {self.partition}")
        for path in (self.data_root, self.split_csv, self.camera_parameters_csv):
            if not path.exists():
                raise FileNotFoundError(path)
        self.camera_parameters = self._read_camera_parameters()
        grouped = defaultdict(list)
        with self.split_csv.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["included_in_public_release"].lower() != "true":
                    continue
                if row["split_partition_name"] != self.partition:
                    continue
                scene = row["scene_name"]
                camera = row["camera_name"]
                if not (self.data_root / scene).is_dir():
                    continue
                grouped[scene, camera].append(int(row["frame_id"]))
        self.records = [
            (scene, camera, tuple(sorted(frame_ids)))
            for ((scene, camera), frame_ids) in sorted(grouped.items())
            if frame_ids
        ]
        self.sequences = [f"{scene}/{camera}" for (scene, camera, _) in self.records]
        self.num_imgs = {
            sequence: len(record[2])
            for (sequence, record) in zip(self.sequences, self.records)
        }
        print(
            f"[Hypersim] Found {len(self.records)} {self.partition} trajectories from {len({record[0] for record in self.records})} scenes in {self.data_root}",
            flush=True,
        )

    def _read_camera_parameters(self):
        parameters = {}
        with self.camera_parameters_csv.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                scene = row["scene_name"]
                width = int(float(row["settings_output_img_width"]))
                height = int(float(row["settings_output_img_height"]))
                metric_scale = float(row["settings_units_info_meters_scale"])
                camera_from_uv = np.array(
                    [
                        [float(row[f"M_cam_from_uv_{i}{j}"]) for j in range(3)]
                        for i in range(3)
                    ],
                    dtype=np.float64,
                )
                parameters[scene] = (width, height, metric_scale, camera_from_uv)
        return parameters

    def __len__(self):
        return len(self.records)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_scene_cache"] = None
        state["_trajectory_cache"] = None
        return state

    @staticmethod
    def _read_hdf5(path):
        with h5py.File(path, "r") as handle:
            return handle["dataset"][:]

    def _load_scene_geometry(self, scene):
        if self._scene_cache is None:
            self._scene_cache = OrderedDict()
        if scene in self._scene_cache:
            value = self._scene_cache.pop(scene)
            self._scene_cache[scene] = value
            return value
        width, height, metric_scale, camera_from_uv = self.camera_parameters[scene]
        pixel_to_uv = np.array(
            [
                [2.0 / width, 0.0, 1.0 / width - 1.0],
                [0.0, -2.0 / height, 1.0 - 1.0 / height],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        cv_from_hypersim = np.diag([1.0, -1.0, -1.0])
        ray_from_pixel = cv_from_hypersim @ camera_from_uv @ pixel_to_uv
        intrinsic = np.linalg.inv(ray_from_pixel)
        intrinsic /= intrinsic[2, 2]
        yy, xx = np.meshgrid(
            np.arange(height, dtype=np.float32),
            np.arange(width, dtype=np.float32),
            indexing="ij",
        )
        pixels = np.stack((xx, yy, np.ones_like(xx)), axis=-1)
        rays = pixels @ ray_from_pixel.T
        distance_to_z = (rays[..., 2] / np.linalg.norm(rays, axis=-1)).astype(
            np.float32
        )
        if not np.all(distance_to_z > 0):
            raise ValueError(f"Non-forward camera rays for {scene}")
        value = (intrinsic.astype(np.float32), distance_to_z, float(metric_scale))
        self._scene_cache[scene] = value
        while len(self._scene_cache) > self.max_cached_scenes:
            self._scene_cache.popitem(last=False)
        return value

    def _load_trajectory(self, scene, camera):
        if self._trajectory_cache is None:
            self._trajectory_cache = OrderedDict()
        key = (scene, camera)
        if key in self._trajectory_cache:
            value = self._trajectory_cache.pop(key)
            self._trajectory_cache[key] = value
            return value
        detail = self.data_root / scene / "_detail" / camera
        frame_ids = self._read_hdf5(
            detail / "camera_keyframe_frame_indices.hdf5"
        ).astype(np.int64)
        positions = self._read_hdf5(detail / "camera_keyframe_positions.hdf5").astype(
            np.float64
        )
        orientations = self._read_hdf5(
            detail / "camera_keyframe_orientations.hdf5"
        ).astype(np.float64)
        if not len(frame_ids) == len(positions) == len(orientations):
            raise ValueError(f"Mismatched poses for {scene}/{camera}")
        _, _, metric_scale, _ = self.camera_parameters[scene]
        cv_to_hypersim = np.diag([1.0, -1.0, -1.0])
        poses = {}
        for frame_id, position, orientation in zip(frame_ids, positions, orientations):
            camera_to_world = np.eye(4, dtype=np.float32)
            camera_to_world[:3, :3] = orientation @ cv_to_hypersim
            camera_to_world[:3, 3] = position * metric_scale
            poses[int(frame_id)] = camera_to_world
        self._trajectory_cache[key] = poses
        while len(self._trajectory_cache) > self.max_cached_trajectories:
            self._trajectory_cache.popitem(last=False)
        return poses

    def _sample_indices(self, frame_count, sample_count, rng):
        if sample_count > frame_count:
            return np.sort(
                rng.choice(frame_count, size=sample_count, replace=True)
            ).tolist()
        stride = int(rng.choice(self.strides))
        maximum_start = frame_count - 1 - stride * (sample_count - 1)
        if maximum_start >= 0:
            start = int(rng.integers(0, maximum_start + 1))
            return (start + stride * np.arange(sample_count)).tolist()
        return np.sort(
            rng.choice(frame_count, size=sample_count, replace=False)
        ).tolist()

    def _get_views(self, index, resolution, rng):
        scene, camera, frame_ids = self.records[index]
        intrinsic, distance_to_z, _ = self._load_scene_geometry(scene)
        poses = self._load_trajectory(scene, camera)
        images_root = self.data_root / scene / "images"
        for attempt in range(self.max_empty_depth_resamples + 1):
            local_indices = self._sample_indices(
                len(frame_ids), int(self.frame_num), rng
            )
            selected_frames = [frame_ids[local_index] for local_index in local_indices]
            self.this_views_info = {
                "scene": scene,
                "camera": camera,
                "frames": selected_frames,
                "depth_resample_attempt": attempt,
            }
            views = []
            empty_depth = False
            for frame_id in selected_frames:
                image_path = (
                    images_root
                    / f"scene_{camera}_final_preview"
                    / f"frame.{frame_id:04d}.tonemap.jpg"
                )
                depth_path = (
                    images_root
                    / f"scene_{camera}_geometry_hdf5"
                    / f"frame.{frame_id:04d}.depth_meters.hdf5"
                )
                image = Image.open(image_path).convert("RGB")
                distance = self._read_hdf5(depth_path).astype(np.float32)
                depth = distance * distance_to_z
                invalid = ~np.isfinite(depth) | (depth <= 0.0)
                depth[invalid] = -1.0
                image, depth, intrinsic_out = self._crop_resize_if_necessary(
                    image,
                    depth,
                    intrinsic.copy(),
                    resolution,
                    rng=rng,
                    info=str(image_path),
                )
                if not np.any(depth > 0.0):
                    empty_depth = True
                    break
                views.append(
                    {
                        "img": image,
                        "depthmap": depth.astype(np.float32),
                        "camera_pose": poses[frame_id].copy(),
                        "camera_intrinsics": intrinsic_out.astype(np.float32),
                        "dataset": self.dataset_label,
                        "label": f"{scene}/{camera}",
                        "instance": f"{frame_id:04d}",
                    }
                )
            if not empty_depth:
                return views
        raise ValueError(
            f"{scene}/{camera}: no {self.frame_num}-view window with nonempty depth after {self.max_empty_depth_resamples + 1} attempts"
        )
