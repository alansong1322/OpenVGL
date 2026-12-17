import csv
import math
import os
from collections import OrderedDict
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np
from PIL import Image
from datasets.base.base_dataset import BaseDataset


class Syn4DDataset(BaseDataset):

    def __init__(
        self,
        data_root,
        split_root=None,
        split_seed=42,
        test_fraction=0.1,
        strides=(1, 2, 3, 4),
        max_depth=300.0,
        max_cached_trajectories=64,
        max_cached_videos=4,
        verbose=False,
        **kwargs,
    ):
        kwargs.setdefault("shuffle", kwargs.get("mode", "train") == "train")
        super().__init__(**kwargs)
        self.dataset_label = "Syn4D"
        self.data_root = Path(data_root)
        self.split_root = Path(split_root) if split_root else None
        self.split_seed = int(split_seed)
        self.test_fraction = float(test_fraction)
        self.strides = tuple((int(stride) for stride in strides))
        self.max_depth = float(max_depth)
        self.max_cached_trajectories = int(max_cached_trajectories)
        self.max_cached_videos = int(max_cached_videos)
        self.verbose = bool(verbose)
        self._trajectory_cache = None
        self._video_cache = None
        if self.mode not in {"train", "test"}:
            raise ValueError(f"Unsupported mode: {self.mode!r}")
        if not self.data_root.is_dir():
            raise FileNotFoundError(self.data_root)
        if not self.strides or any((stride <= 0 for stride in self.strides)):
            raise ValueError(f"Invalid strides: {self.strides}")
        all_scenes = sorted(
            (path.name for path in self.data_root.iterdir() if path.is_dir())
        )
        selected_scenes = self._select_scenes(all_scenes)
        records = []
        for scene_name in selected_scenes:
            scene_dir = self.data_root / scene_name
            metadata_dir = scene_dir / "ground_truth" / "meta_exr_csv"
            for camera_csv in sorted(metadata_dir.glob("*_camera.csv")):
                sequence_name = camera_csv.name.removesuffix("_camera.csv")
                video_path = scene_dir / "mp4" / f"{sequence_name}.mp4"
                depth_dir = scene_dir / "exr_layers" / "depth" / sequence_name
                if not video_path.is_file() or not depth_dir.is_dir():
                    if self.verbose:
                        print(
                            f"[Syn4D] Skipping incomplete trajectory {camera_csv}",
                            flush=True,
                        )
                    continue
                with camera_csv.open(newline="", encoding="utf-8") as handle:
                    frame_count = sum((1 for _ in handle)) - 1
                if frame_count <= 0:
                    continue
                records.append(
                    (
                        scene_name,
                        sequence_name,
                        str(camera_csv),
                        str(video_path),
                        str(depth_dir),
                        frame_count,
                    )
                )
        self.records = records
        self.sequences = [
            f"{scene_name}/{sequence_name}"
            for (scene_name, sequence_name, *_) in records
        ]
        self.num_imgs = {
            sequence: record[-1] for (sequence, record) in zip(self.sequences, records)
        }
        print(
            f"[Syn4D] Found {len(records)} {self.mode} trajectories from {len(selected_scenes)} scenes in {self.data_root}",
            flush=True,
        )

    def _select_scenes(self, all_scenes):
        if not all_scenes:
            raise RuntimeError(f"No Syn4D scenes found in {self.data_root}")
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
                raise KeyError(f"Missing Syn4D scenes: {sorted(missing)[:5]}")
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

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_trajectory_cache"] = None
        state["_video_cache"] = None
        return state

    def _load_trajectory(self, record):
        if self._trajectory_cache is None:
            self._trajectory_cache = OrderedDict()
        camera_csv = record[2]
        if camera_csv in self._trajectory_cache:
            metadata = self._trajectory_cache.pop(camera_csv)
            self._trajectory_cache[camera_csv] = metadata
            return metadata
        rows = []
        with open(camera_csv, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                rows.append(row)
        if len(rows) != record[-1]:
            raise ValueError(
                f"{camera_csv}: found {len(rows)} rows, expected {record[-1]}"
            )
        metadata = rows
        self._trajectory_cache[camera_csv] = metadata
        while len(self._trajectory_cache) > self.max_cached_trajectories:
            self._trajectory_cache.popitem(last=False)
        return metadata

    def _read_video_frame(self, video_path, frame_index):
        if self._video_cache is None:
            self._video_cache = OrderedDict()
        if video_path in self._video_cache:
            capture = self._video_cache.pop(video_path)
            self._video_cache[video_path] = capture
        else:
            capture = cv2.VideoCapture(video_path)
            if not capture.isOpened():
                raise FileNotFoundError(video_path)
            self._video_cache[video_path] = capture
            while len(self._video_cache) > self.max_cached_videos:
                _, old_capture = self._video_cache.popitem(last=False)
                old_capture.release()
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        success, image_bgr = capture.read()
        if not success:
            raise RuntimeError(
                f"Could not decode frame {frame_index} from {video_path}"
            )
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(image_rgb)

    @staticmethod
    def _read_exr_depth(path):
        try:
            import Imath
            import OpenEXR

            image = OpenEXR.InputFile(str(path))
            header = image.header()
            data_window = header["dataWindow"]
            width = data_window.max.x - data_window.min.x + 1
            height = data_window.max.y - data_window.min.y + 1
            pixels = image.channel("Depth", Imath.PixelType(Imath.PixelType.FLOAT))
            depth = np.frombuffer(pixels, dtype=np.float32).reshape(height, width)
        except (ImportError, KeyError, RuntimeError):
            depth = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR)
            if depth is None:
                raise RuntimeError(
                    f"Could not decode {path}; install the OpenEXR Python package"
                )
            if depth.ndim == 3:
                depth = depth[..., 0]
            depth = depth.astype(np.float32, copy=False)
        return depth

    @staticmethod
    def _camera_from_row(row):
        yaw = math.radians(float(row["yaw"]))
        pitch = math.radians(float(row["pitch"]))
        roll = math.radians(float(row["roll"]))
        cy, sy = (math.cos(yaw), math.sin(yaw))
        cp, sp = (math.cos(pitch), math.sin(pitch))
        cr, sr = (math.cos(roll), math.sin(roll))
        rotation_yaw = np.array(
            [[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        rotation_pitch = np.array(
            [[cp, 0.0, -sp], [0.0, 1.0, 0.0], [sp, 0.0, cp]], dtype=np.float64
        )
        rotation_roll = np.array(
            [[1.0, 0.0, 0.0], [0.0, cr, sr], [0.0, -sr, cr]], dtype=np.float64
        )
        camera_to_unreal = np.array(
            [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64
        )
        unreal_to_right_handed = np.diag([1.0, -1.0, 1.0])
        camera_pose = np.eye(4, dtype=np.float32)
        camera_pose[:3, :3] = (
            unreal_to_right_handed
            @ rotation_yaw
            @ rotation_pitch
            @ rotation_roll
            @ camera_to_unreal
        ).astype(np.float32)
        unreal_position = np.array(
            [float(row["x"]), float(row["y"]), float(row["z"])], dtype=np.float64
        )
        camera_pose[:3, 3] = (unreal_to_right_handed @ unreal_position / 100.0).astype(
            np.float32
        )
        return camera_pose

    @staticmethod
    def _intrinsics_from_row(row, width, height):
        focal_length = float(row["focal_length"])
        sensor_width = float(row["sensor_width"])
        sensor_height = float(row["sensor_height"])
        return np.array(
            [
                [focal_length / sensor_width * width, 0.0, width / 2.0],
                [0.0, focal_length / sensor_height * height, height / 2.0],
                [0.0, 0.0, 1.0],
            ],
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
        scene_name, sequence_name, _, video_path, depth_dir, frame_count = record
        rows = self._load_trajectory(record)
        local_indices = self._sample_indices(frame_count, int(self.frame_num), rng)
        self.this_views_info = {
            "scene": scene_name,
            "sequence": sequence_name,
            "indices": local_indices,
        }
        views = []
        for local_index in local_indices:
            row = rows[local_index]
            frame_name = row["name"]
            try:
                video_frame_index = int(Path(frame_name).stem.rsplit("_", 1)[1])
            except (IndexError, ValueError) as error:
                raise ValueError(
                    f"Unexpected Syn4D frame name: {frame_name}"
                ) from error
            image = self._read_video_frame(video_path, video_frame_index)
            depth_path = Path(depth_dir) / frame_name.replace(".png", "_depth.exr")
            depth = self._read_exr_depth(depth_path) / 100.0
            depth = depth.astype(np.float32, copy=False)
            invalid = ~np.isfinite(depth) | (depth <= 0.0) | (depth > self.max_depth)
            depth[invalid] = -1.0
            intrinsic = self._intrinsics_from_row(row, *image.size)
            camera_pose = self._camera_from_row(row)
            image, depth, intrinsic = self._crop_resize_if_necessary(
                image,
                depth,
                intrinsic,
                resolution,
                rng=rng,
                info=f"{scene_name}/{sequence_name}/{frame_name}",
            )
            views.append(
                {
                    "img": image,
                    "depthmap": depth,
                    "camera_pose": camera_pose,
                    "camera_intrinsics": intrinsic.astype(np.float32),
                    "dataset": self.dataset_label,
                    "label": f"{scene_name}/{sequence_name}",
                    "instance": Path(frame_name).stem,
                }
            )
        return views
