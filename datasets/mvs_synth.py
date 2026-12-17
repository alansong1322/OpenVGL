import json
import os
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np
from PIL import Image
from datasets.base.base_dataset import BaseDataset


class MVSSynthDataset(BaseDataset):

    def __init__(
        self,
        data_root,
        split_root=None,
        split_seed=42,
        test_fraction=0.1,
        strides=(1, 2, 3, 4, 5),
        max_depth=500.0,
        verbose=False,
        **kwargs,
    ):
        kwargs.setdefault("shuffle", kwargs.get("mode", "train") == "train")
        super().__init__(**kwargs)
        self.dataset_label = "MVS-Synth"
        self.data_root = Path(data_root)
        self.split_root = Path(split_root) if split_root else None
        self.split_seed = int(split_seed)
        self.test_fraction = float(test_fraction)
        self.strides = tuple((int(stride) for stride in strides))
        self.max_depth = float(max_depth)
        self.verbose = bool(verbose)
        if self.mode not in {"train", "test"}:
            raise ValueError(f"Unsupported mode: {self.mode!r}")
        if not self.data_root.is_dir():
            raise FileNotFoundError(self.data_root)
        if not self.strides or any((stride <= 0 for stride in self.strides)):
            raise ValueError(f"Invalid strides: {self.strides}")
        all_sequences = sorted(
            (
                path.name
                for path in self.data_root.iterdir()
                if path.is_dir()
                and (path / "images").is_dir()
                and (path / "depths").is_dir()
                and (path / "poses").is_dir()
            )
        )
        selected_sequences = self._select_sequences(all_sequences)
        records = []
        for sequence_name in selected_sequences:
            sequence_dir = self.data_root / sequence_name
            image_stems = {
                path.stem for path in (sequence_dir / "images").glob("*.png")
            }
            depth_stems = {
                path.stem for path in (sequence_dir / "depths").glob("*.exr")
            }
            pose_stems = {path.stem for path in (sequence_dir / "poses").glob("*.json")}
            frame_stems = tuple(sorted(image_stems & depth_stems & pose_stems))
            if frame_stems:
                records.append((sequence_name, str(sequence_dir), frame_stems))
            elif self.verbose:
                print(f"[MVS-Synth] Skipping incomplete {sequence_dir}", flush=True)
        self.records = records
        self.sequences = [record[0] for record in records]
        self.num_imgs = {record[0]: len(record[-1]) for record in records}
        print(
            f"[MVS-Synth] Found {len(records)} {self.mode} trajectories in {self.data_root}",
            flush=True,
        )

    def _select_sequences(self, all_sequences):
        if not all_sequences:
            raise RuntimeError(f"No MVS-Synth sequences found in {self.data_root}")
        if self.split_root is not None:
            split_file = self.split_root / f"{self.mode}_sequences.txt"
            if not split_file.is_file():
                raise FileNotFoundError(split_file)
            requested = {
                line.strip()
                for line in split_file.read_text().splitlines()
                if line.strip()
            }
            missing = requested - set(all_sequences)
            if missing:
                raise KeyError(f"Missing MVS-Synth sequences: {sorted(missing)[:5]}")
            return sorted(requested)
        if not 0.0 < self.test_fraction < 1.0:
            raise ValueError(f"Invalid test_fraction: {self.test_fraction}")
        shuffled = list(all_sequences)
        np.random.default_rng(self.split_seed).shuffle(shuffled)
        test_count = max(1, int(round(len(shuffled) * self.test_fraction)))
        test_sequences = set(shuffled[:test_count])
        if self.mode == "test":
            return sorted(test_sequences)
        return sorted(set(shuffled) - test_sequences)

    def __len__(self):
        return len(self.records)

    @staticmethod
    def _load_depth(path):
        depth = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR)
        if depth is None:
            raise RuntimeError(f"Could not decode MVS-Synth depth {path}")
        if depth.ndim == 3:
            depth = depth[..., 0]
        return depth.astype(np.float32, copy=False)

    @staticmethod
    def _load_camera(path):
        with path.open(encoding="utf-8") as handle:
            camera = json.load(handle)
        intrinsic = np.array(
            [
                [camera["f_x"], 0.0, camera["c_x"]],
                [0.0, camera["f_y"], camera["c_y"]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        world_to_camera = np.asarray(camera["extrinsic"], dtype=np.float64)
        if world_to_camera.shape != (4, 4):
            raise ValueError(
                f"{path}: expected 4x4 extrinsic, got {world_to_camera.shape}"
            )
        world_axis_swap = np.array(
            [
                [0.0, 1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        camera_pose = world_axis_swap @ np.linalg.inv(world_to_camera)
        return (intrinsic, camera_pose.astype(np.float32))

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
        sequence_name, sequence_path, frame_stems = self.records[index]
        local_indices = self._sample_indices(len(frame_stems), int(self.frame_num), rng)
        self.this_views_info = {"sequence": sequence_name, "indices": local_indices}
        sequence_dir = Path(sequence_path)
        views = []
        for local_index in local_indices:
            stem = frame_stems[local_index]
            image_path = sequence_dir / "images" / f"{stem}.png"
            depth_path = sequence_dir / "depths" / f"{stem}.exr"
            pose_path = sequence_dir / "poses" / f"{stem}.json"
            with Image.open(image_path) as handle:
                image = handle.convert("RGB")
            depth = self._load_depth(depth_path)
            invalid = ~np.isfinite(depth) | (depth <= 0.0)
            if self.max_depth > 0.0:
                invalid |= depth > self.max_depth
            depth[invalid] = -1.0
            intrinsic, camera_pose = self._load_camera(pose_path)
            image, depth, intrinsic = self._crop_resize_if_necessary(
                image, depth, intrinsic, resolution, rng=rng, info=str(image_path)
            )
            views.append(
                {
                    "img": image,
                    "depthmap": depth.astype(np.float32, copy=False),
                    "camera_pose": camera_pose,
                    "camera_intrinsics": intrinsic.astype(np.float32),
                    "dataset": self.dataset_label,
                    "label": sequence_name,
                    "instance": stem,
                }
            )
        return views
