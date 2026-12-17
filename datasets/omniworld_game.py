import csv
import json
from collections import OrderedDict
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from datasets.base.base_dataset import BaseDataset
from openvgl.utils.geometry import se3_inverse


class OmniWorldGameDataset(BaseDataset):

    def __init__(
        self,
        data_root,
        split_root,
        metadata_csv=None,
        use_metric_scale=True,
        strides=(8, 10, 12, 15),
        max_cached_cameras=64,
        verbose=False,
        **kwargs,
    ):
        kwargs.setdefault("shuffle", kwargs.get("mode", "train") == "train")
        super().__init__(**kwargs)
        self.dataset_label = "Omniworld"
        self.data_root = Path(data_root)
        self.split_root = Path(split_root)
        self.metadata_csv = Path(metadata_csv) if metadata_csv else None
        self.use_metric_scale = bool(use_metric_scale)
        self.strides = tuple((int(stride) for stride in strides))
        self.max_cached_cameras = int(max_cached_cameras)
        self.verbose = verbose
        self._camera_cache = None
        if self.mode not in {"train", "test"}:
            raise ValueError(f"Unsupported mode: {self.mode!r}")
        if not self.data_root.is_dir():
            raise FileNotFoundError(self.data_root)
        sequence_file = self.split_root / f"{self.mode}_sequences.txt"
        if not sequence_file.is_file():
            raise FileNotFoundError(sequence_file)
        requested_sequences = [
            line.strip()
            for line in sequence_file.read_text().splitlines()
            if line.strip()
        ]
        split_info_cache = {}
        records = []
        for sequence_name in requested_sequences:
            scene_id, split_index_text = sequence_name.rsplit("_", 1)
            split_index = int(split_index_text)
            scene_dir = self.data_root / scene_id
            if scene_id not in split_info_cache:
                split_path = scene_dir / "split_info.json"
                if not split_path.is_file():
                    raise FileNotFoundError(split_path)
                split_info_cache[scene_id] = json.loads(split_path.read_text())
            split_info = split_info_cache[scene_id]
            if not 0 <= split_index < len(split_info["split"]):
                raise IndexError(sequence_name)
            frame_indices = tuple((int(i) for i in split_info["split"][split_index]))
            if not frame_indices:
                continue
            records.append((sequence_name, scene_id, split_index, frame_indices))
        self.records = records
        self.sequences = [record[0] for record in records]
        self.num_imgs = {record[0]: len(record[3]) for record in records}
        self.metric_scales = self._load_metric_scales(split_info_cache)
        print(
            f"[Omniworld] Found {len(self.records)} {self.mode} sequences from {len(split_info_cache)} base captures in {self.data_root}",
            flush=True,
        )

    def _load_metric_scales(self, split_info_cache):
        scene_ids = set(split_info_cache)
        if not self.use_metric_scale:
            return {scene_id: 1.0 for scene_id in scene_ids}
        if self.metadata_csv is None or not self.metadata_csv.is_file():
            raise FileNotFoundError(self.metadata_csv)
        scales = {}
        with self.metadata_csv.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                scene_id = row["UID"]
                if scene_id in scene_ids:
                    scale = float(row["Metric Scale"])
                    if not np.isfinite(scale) or scale <= 0:
                        raise ValueError(f"Bad metric scale for {scene_id}: {scale}")
                    scales[scene_id] = scale
        missing = scene_ids - set(scales)
        if missing:
            raise KeyError(f"Missing metric scales for {sorted(missing)[:5]}")
        return scales

    def __len__(self):
        return len(self.records)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_camera_cache"] = None
        return state

    def _load_camera(self, scene_id, split_index, expected_length):
        if self._camera_cache is None:
            self._camera_cache = OrderedDict()
        key = (scene_id, split_index)
        if key in self._camera_cache:
            camera = self._camera_cache.pop(key)
            self._camera_cache[key] = camera
            return camera
        path = self.data_root / scene_id / "camera" / f"split_{split_index}.json"
        metadata = json.loads(path.read_text())
        quat_wxyz = np.asarray(metadata["quats"], dtype=np.float64)
        quat_xyzw = np.concatenate((quat_wxyz[:, 1:], quat_wxyz[:, :1]), axis=1)
        rotations = Rotation.from_quat(quat_xyzw).as_matrix().astype(np.float32)
        translations = np.asarray(metadata["trans"], dtype=np.float32)
        focals = np.asarray(metadata["focals"], dtype=np.float32)
        for name, values in (
            ("rotations", rotations),
            ("translations", translations),
            ("focals", focals),
        ):
            if len(values) != expected_length:
                raise ValueError(
                    f"{path}: {name} has {len(values)} entries, expected {expected_length}"
                )
        camera = (
            rotations,
            translations,
            focals,
            float(metadata["cx"]),
            float(metadata["cy"]),
        )
        self._camera_cache[key] = camera
        while len(self._camera_cache) > self.max_cached_cameras:
            self._camera_cache.popitem(last=False)
        return camera

    def _sample_local_indices(self, frame_count, sample_count, rng):
        if frame_count <= 0:
            raise ValueError("Cannot sample an empty sequence")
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

    @staticmethod
    def _decode_depth(path, metric_scale):
        encoded = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH)
        if encoded is None:
            raise FileNotFoundError(path)
        normalized = encoded.astype(np.float32) / 65535.0
        normalized = np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)
        near_mask = normalized < 0.0015
        far_mask = normalized > 65500.0 / 65535.0
        percentile_values = normalized[~far_mask]
        if percentile_values.size:
            far_threshold = np.percentile(percentile_values, 95)
            far_mask |= normalized > far_threshold
        invalid_mask = near_mask | far_mask
        near, far = (1.0, 1000.0)
        depth = normalized / (far - normalized * (far - near)) / 0.004
        depth[invalid_mask] = -1.0
        depth[~invalid_mask] *= metric_scale
        return depth

    def _get_views(self, index, resolution, rng):
        sequence_name, scene_id, split_index, frame_indices = self.records[index]
        sample_count = int(self.frame_num)
        local_indices = self._sample_local_indices(
            len(frame_indices), sample_count, rng
        )
        self.this_views_info = {"scene": sequence_name, "local_indices": local_indices}
        rotations, translations, focals, cx, cy = self._load_camera(
            scene_id, split_index, len(frame_indices)
        )
        metric_scale = self.metric_scales[scene_id]
        scene_dir = self.data_root / scene_id
        views = []
        for local_index in local_indices:
            frame_index = frame_indices[local_index]
            filename = f"{frame_index:06d}.png"
            image_path = scene_dir / "color" / filename
            depth_path = scene_dir / "depth" / filename
            image = Image.open(image_path).convert("RGB")
            depth = self._decode_depth(depth_path, metric_scale)
            intrinsic = np.array(
                [
                    [focals[local_index], 0.0, cx],
                    [0.0, focals[local_index], cy],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            )
            world_to_camera = np.eye(4, dtype=np.float32)
            world_to_camera[:3, :3] = rotations[local_index]
            world_to_camera[:3, 3] = translations[local_index] * metric_scale
            camera_to_world = se3_inverse(world_to_camera)
            image, depth, intrinsic = self._crop_resize_if_necessary(
                image, depth, intrinsic, resolution, rng=rng, info=str(image_path)
            )
            views.append(
                {
                    "img": image,
                    "depthmap": depth,
                    "camera_pose": camera_to_world.astype(np.float32),
                    "camera_intrinsics": intrinsic.astype(np.float32),
                    "dataset": self.dataset_label,
                    "label": sequence_name,
                    "instance": f"{frame_index:06d}",
                }
            )
        return views
