import gzip
import json
from pathlib import Path
import numpy as np
from PIL import Image
from datasets.base.base_dataset import BaseDataset


class DynamicReplicaDataset(BaseDataset):

    def __init__(
        self,
        data_root,
        split=None,
        camera_names=("left", "right"),
        strides=(1, 2, 3, 4, 5),
        max_depth=200.0,
        use_depth_mask=False,
        verbose=False,
        **kwargs,
    ):
        kwargs.setdefault("shuffle", kwargs.get("mode", "train") == "train")
        super().__init__(**kwargs)
        self.dataset_label = "DynamicReplica"
        self.data_root = Path(data_root)
        self.split = str(split or ("train" if self.mode == "train" else "test"))
        self.camera_names = tuple((str(name) for name in camera_names))
        self.strides = tuple((int(stride) for stride in strides))
        self.max_depth = float(max_depth)
        self.use_depth_mask = bool(use_depth_mask)
        self.verbose = bool(verbose)
        if self.mode not in {"train", "test"}:
            raise ValueError(f"Unsupported mode: {self.mode!r}")
        if self.split not in {"train", "valid", "test"}:
            raise ValueError(f"Unsupported Dynamic Replica split: {self.split!r}")
        if not self.data_root.is_dir():
            raise FileNotFoundError(self.data_root)
        if not self.strides or any((stride <= 0 for stride in self.strides)):
            raise ValueError(f"Invalid strides: {self.strides}")
        split_dir = self.data_root / self.split
        annotation_path = split_dir / f"frame_annotations_{self.split}.jgz"
        if not annotation_path.is_file():
            raise FileNotFoundError(annotation_path)
        with gzip.open(annotation_path, "rt", encoding="utf-8") as handle:
            annotations = json.load(handle)
        grouped = {}
        for annotation in annotations:
            camera_name = annotation.get("camera_name")
            if camera_name not in self.camera_names:
                continue
            key = (annotation["sequence_name"], camera_name)
            grouped.setdefault(key, []).append(annotation)
        del annotations
        records = []
        for (sequence_name, camera_name), frames in sorted(grouped.items()):
            frames.sort(key=lambda item: int(item["frame_number"]))
            frame_numbers = np.asarray(
                [int(item["frame_number"]) for item in frames], dtype=np.int32
            )
            if frame_numbers.size == 0:
                continue
            image_paths = tuple((item["image"]["path"] for item in frames))
            depth_paths = tuple((item["depth"]["path"] for item in frames))
            mask_paths = tuple((item["depth"].get("mask_path") for item in frames))
            rotations = np.asarray(
                [item["viewpoint"]["R"] for item in frames], dtype=np.float32
            )
            translations = np.asarray(
                [item["viewpoint"]["T"] for item in frames], dtype=np.float32
            )
            image_sizes = np.asarray(
                [item["image"]["size"] for item in frames], dtype=np.int32
            )
            focal_lengths = np.asarray(
                [item["viewpoint"]["focal_length"] for item in frames], dtype=np.float32
            )
            principal_points = np.asarray(
                [item["viewpoint"]["principal_point"] for item in frames],
                dtype=np.float32,
            )
            intrinsic_formats = {
                item["viewpoint"]["intrinsics_format"] for item in frames
            }
            if intrinsic_formats != {"ndc_isotropic"}:
                raise ValueError(
                    f"{sequence_name}/{camera_name}: unsupported intrinsics formats {sorted(intrinsic_formats)}"
                )
            depth_scales = np.asarray(
                [item["depth"].get("scale_adjustment", 1.0) for item in frames],
                dtype=np.float32,
            )
            records.append(
                {
                    "sequence_name": sequence_name,
                    "camera_name": camera_name,
                    "split_dir": str(split_dir),
                    "frame_numbers": frame_numbers,
                    "image_paths": image_paths,
                    "depth_paths": depth_paths,
                    "mask_paths": mask_paths,
                    "rotations": rotations,
                    "translations": translations,
                    "image_sizes": image_sizes,
                    "focal_lengths": focal_lengths,
                    "principal_points": principal_points,
                    "depth_scales": depth_scales,
                }
            )
        self.records = records
        self.sequences = [
            f"{record['sequence_name']}/{record['camera_name']}" for record in records
        ]
        self.num_imgs = {
            sequence: int(len(record["frame_numbers"]))
            for (sequence, record) in zip(self.sequences, records)
        }
        print(
            f"[DynamicReplica] Found {len(records)} {self.split} camera trajectories in {self.data_root}",
            flush=True,
        )

    def __len__(self):
        return len(self.records)

    @staticmethod
    def _decode_depth(path, scale_adjustment):
        with Image.open(path) as handle:
            encoded = np.asarray(handle, dtype=np.uint16)
        depth = np.ascontiguousarray(encoded).view(np.float16)
        return depth.astype(np.float32) * float(scale_adjustment)

    @staticmethod
    def _intrinsics(image_size_hw, focal_length, principal_point):
        height, width = (float(value) for value in image_size_hw)
        half_size_wh = np.asarray((width, height), dtype=np.float32) / 2.0
        scale = float(half_size_wh.min())
        focal_px = np.asarray(focal_length, dtype=np.float32) * scale
        principal_px = (
            half_size_wh - np.asarray(principal_point, dtype=np.float32) * scale
        )
        return np.array(
            [
                [focal_px[0], 0.0, principal_px[0]],
                [0.0, focal_px[1], principal_px[1]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _camera_pose(rotation, translation):
        axis_flip = np.diag((-1.0, -1.0, 1.0)).astype(np.float32)
        rotation = np.asarray(rotation, dtype=np.float32)
        translation = np.asarray(translation, dtype=np.float32)
        camera_pose = np.eye(4, dtype=np.float32)
        camera_pose[:3, :3] = rotation @ axis_flip
        camera_pose[:3, 3] = -(rotation @ translation)
        return camera_pose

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
        local_indices = self._sample_indices(
            len(record["frame_numbers"]), int(self.frame_num), rng
        )
        split_dir = Path(record["split_dir"])
        sequence_name = record["sequence_name"]
        camera_name = record["camera_name"]
        self.this_views_info = {
            "sequence": sequence_name,
            "camera": camera_name,
            "indices": local_indices,
        }
        views = []
        for local_index in local_indices:
            image_path = split_dir / record["image_paths"][local_index]
            depth_path = split_dir / record["depth_paths"][local_index]
            mask_relative = record["mask_paths"][local_index]
            with Image.open(image_path) as handle:
                image = handle.convert("RGB")
            depth = self._decode_depth(depth_path, record["depth_scales"][local_index])
            invalid = ~np.isfinite(depth) | (depth <= 0.0)
            if self.max_depth > 0.0:
                invalid |= depth > self.max_depth
            if self.use_depth_mask and mask_relative:
                with Image.open(split_dir / mask_relative) as handle:
                    valid_mask = np.asarray(handle.convert("L")) > 0
                if valid_mask.shape != depth.shape:
                    raise ValueError(
                        f"Depth/mask shape mismatch for {depth_path}: {depth.shape} vs {valid_mask.shape}"
                    )
                invalid |= ~valid_mask
            depth[invalid] = -1.0
            intrinsic = self._intrinsics(
                record["image_sizes"][local_index],
                record["focal_lengths"][local_index],
                record["principal_points"][local_index],
            )
            camera_pose = self._camera_pose(
                record["rotations"][local_index], record["translations"][local_index]
            )
            image, depth, intrinsic = self._crop_resize_if_necessary(
                image, depth, intrinsic, resolution, rng=rng, info=str(image_path)
            )
            frame_number = int(record["frame_numbers"][local_index])
            views.append(
                {
                    "img": image,
                    "depthmap": depth,
                    "camera_pose": camera_pose,
                    "camera_intrinsics": intrinsic.astype(np.float32),
                    "dataset": self.dataset_label,
                    "label": f"{sequence_name}/{camera_name}",
                    "instance": str(frame_number),
                }
            )
        return views
