import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np
from PIL import Image
from datasets.base.base_dataset import BaseDataset


class MegaSynthDataset(BaseDataset):

    def __init__(
        self,
        data_root,
        split_root=None,
        split_seed=42,
        test_fraction=0.1,
        max_depth=20.0,
        max_cached_scenes=64,
        verbose=False,
        **kwargs,
    ):
        kwargs.setdefault("shuffle", kwargs.get("mode", "train") == "train")
        super().__init__(**kwargs)
        self.dataset_label = "MegaSynth"
        self.data_root = Path(data_root)
        self.split_root = Path(split_root) if split_root else None
        self.split_seed = int(split_seed)
        self.test_fraction = float(test_fraction)
        self.max_depth = float(max_depth)
        self.max_cached_scenes = int(max_cached_scenes)
        self.verbose = bool(verbose)
        self._camera_cache = None
        if self.mode not in {"train", "test"}:
            raise ValueError(f"Unsupported mode: {self.mode!r}")
        if not self.data_root.is_dir():
            raise FileNotFoundError(self.data_root)
        camera_paths = sorted(self.data_root.glob("**/hanwen/opencv_cameras.json"))
        selected_scene_keys = self._select_scene_keys(
            [self._scene_key(path) for path in camera_paths]
        )
        records = []
        for camera_path in camera_paths:
            scene_key = self._scene_key(camera_path)
            if scene_key not in selected_scene_keys:
                continue
            with camera_path.open(encoding="utf-8") as handle:
                metadata = json.load(handle)
            frames = metadata.get("frames", [])
            if not frames:
                continue
            scene_dir = camera_path.parent
            complete = []
            for frame_index, frame in enumerate(frames):
                image_path = scene_dir / frame["file_path"]
                depth_path = self._depth_path(image_path)
                if image_path.is_file() and depth_path.is_file():
                    complete.append(frame_index)
                elif self.verbose:
                    print(f"[MegaSynth] Missing RGB/depth for {image_path}", flush=True)
            if complete:
                records.append(
                    (scene_key, str(scene_dir), str(camera_path), tuple(complete))
                )
        self.records = records
        self.sequences = [record[0] for record in records]
        self.num_imgs = {record[0]: len(record[-1]) for record in records}
        print(
            f"[MegaSynth] Found {len(records)} {self.mode} scenes in {self.data_root}",
            flush=True,
        )

    def _scene_key(self, camera_path):
        scene_dir = camera_path.parent.parent
        try:
            return scene_dir.relative_to(self.data_root).as_posix()
        except ValueError:
            return scene_dir.as_posix()

    def _select_scene_keys(self, all_scene_keys):
        all_scene_keys = sorted(set(all_scene_keys))
        if not all_scene_keys:
            raise RuntimeError(f"No MegaSynth scenes found in {self.data_root}")
        if self.split_root is not None:
            split_file = self.split_root / f"{self.mode}_scenes.txt"
            if not split_file.is_file():
                raise FileNotFoundError(split_file)
            requested = {
                line.strip()
                for line in split_file.read_text().splitlines()
                if line.strip()
            }
            missing = requested - set(all_scene_keys)
            if missing:
                raise KeyError(f"Missing MegaSynth scenes: {sorted(missing)[:5]}")
            return requested
        if not 0.0 < self.test_fraction < 1.0:
            raise ValueError(f"Invalid test_fraction: {self.test_fraction}")
        threshold = int(round(self.test_fraction * 10000))
        test_scenes = {
            key
            for key in all_scene_keys
            if int.from_bytes(
                hashlib.sha256(f"{self.split_seed}:{key}".encode("utf-8")).digest()[:8],
                "big",
            )
            % 10000
            < threshold
        }
        if not test_scenes:
            test_scenes.add(all_scene_keys[0])
        return test_scenes if self.mode == "test" else set(all_scene_keys) - test_scenes

    def __len__(self):
        return len(self.records)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_camera_cache"] = None
        return state

    def _load_camera_metadata(self, camera_path):
        if self._camera_cache is None:
            self._camera_cache = OrderedDict()
        if camera_path in self._camera_cache:
            metadata = self._camera_cache.pop(camera_path)
            self._camera_cache[camera_path] = metadata
            return metadata
        with open(camera_path, encoding="utf-8") as handle:
            metadata = json.load(handle)["frames"]
        self._camera_cache[camera_path] = metadata
        while len(self._camera_cache) > self.max_cached_scenes:
            self._camera_cache.popitem(last=False)
        return metadata

    @staticmethod
    def _depth_path(image_path):
        name = image_path.name
        if name.endswith("_rgba.png"):
            name = name[: -len("_rgba.png")] + "_depth.exr"
        elif name.endswith("_rgba.exr"):
            name = name[: -len("_rgba.exr")] + "_depth.exr"
        else:
            name = image_path.stem + "_depth.exr"
        return image_path.with_name(name)

    @staticmethod
    def _read_exr(path):
        depth = cv2.imread(str(path), cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
        if depth is None:
            raise RuntimeError(f"Could not decode MegaSynth depth {path}")
        if depth.ndim == 3:
            depth = depth[..., 0]
        return depth.astype(np.float32, copy=False)

    @staticmethod
    def _intrinsics(frame):
        return np.array(
            [
                [frame["fx"], 0.0, frame["cx"]],
                [0.0, frame["fy"], frame["cy"]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _range_to_z_depth(depth_range, intrinsic):
        height, width = depth_range.shape
        x = (np.arange(width, dtype=np.float32) - intrinsic[0, 2]) / intrinsic[0, 0]
        y = (np.arange(height, dtype=np.float32) - intrinsic[1, 2]) / intrinsic[1, 1]
        ray_scale = np.sqrt(1.0 + y[:, None] ** 2 + x[None, :] ** 2)
        return depth_range / ray_scale

    def _sample_indices(self, frame_count, sample_count, rng):
        if sample_count > frame_count:
            return np.sort(
                rng.choice(frame_count, size=sample_count, replace=True)
            ).tolist()
        return np.sort(
            rng.choice(frame_count, size=sample_count, replace=False)
        ).tolist()

    def _get_views(self, index, resolution, rng):
        scene_key, scene_dir, camera_path, complete_indices = self.records[index]
        frames = self._load_camera_metadata(camera_path)
        sampled = self._sample_indices(len(complete_indices), int(self.frame_num), rng)
        frame_indices = [complete_indices[position] for position in sampled]
        self.this_views_info = {"scene": scene_key, "indices": frame_indices}
        scene_dir = Path(scene_dir)
        views = []
        for frame_index in frame_indices:
            frame = frames[frame_index]
            image_path = scene_dir / frame["file_path"]
            depth_path = self._depth_path(image_path)
            with Image.open(image_path) as handle:
                image = handle.convert("RGB")
            intrinsic = self._intrinsics(frame)
            depth = self._range_to_z_depth(self._read_exr(depth_path), intrinsic)
            invalid = ~np.isfinite(depth) | (depth <= 0.0)
            if self.max_depth > 0.0:
                invalid |= depth > self.max_depth
            depth[invalid] = -1.0
            world_to_camera = np.asarray(frame["w2c"], dtype=np.float64)
            if world_to_camera.shape != (4, 4):
                raise ValueError(
                    f"{camera_path}: expected 4x4 w2c, got {world_to_camera.shape}"
                )
            camera_pose = np.linalg.inv(world_to_camera).astype(np.float32)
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
                    "label": scene_key,
                    "instance": image_path.stem,
                }
            )
        return views
