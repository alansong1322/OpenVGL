from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from datasets.base.base_dataset import BaseDataset

TRAIN_SCENES = ("Scene01", "Scene02", "Scene06", "Scene18")
TEST_SCENES = ("Scene20",)


class VirtualKITTI2Dataset(BaseDataset):

    def __init__(self, data_root, strides=(1, 2, 3, 4, 5), verbose=False, **kwargs):
        kwargs.setdefault("shuffle", kwargs.get("mode", "train") == "train")
        super().__init__(**kwargs)
        self.dataset_label = "VirtualKitti"
        self.data_root = Path(data_root)
        self.strides = tuple((int(x) for x in strides))
        self.verbose = bool(verbose)
        if self.mode == "train":
            requested_scenes = TRAIN_SCENES
        elif self.mode == "test":
            requested_scenes = TEST_SCENES
        else:
            raise ValueError(f"Unsupported mode: {self.mode}")
        if not self.data_root.is_dir():
            raise FileNotFoundError(self.data_root)
        self.records = []
        self.camera_metadata = {}
        for scene_name in requested_scenes:
            scene_dir = self.data_root / scene_name
            if not scene_dir.is_dir():
                raise FileNotFoundError(scene_dir)
            for variation_dir in sorted(
                (path for path in scene_dir.iterdir() if path.is_dir())
            ):
                intrinsic_path = variation_dir / "intrinsic.txt"
                extrinsic_path = variation_dir / "extrinsic.txt"
                if not intrinsic_path.is_file() or not extrinsic_path.is_file():
                    continue
                intrinsic_rows = np.atleast_2d(np.loadtxt(intrinsic_path, skiprows=1))
                extrinsic_rows = np.atleast_2d(np.loadtxt(extrinsic_path, skiprows=1))
                intrinsics = {}
                for row in intrinsic_rows:
                    frame_id = int(row[0])
                    camera_id = int(row[1])
                    fx, fy, cx, cy = row[2:6]
                    intrinsics[frame_id, camera_id] = np.array(
                        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
                        dtype=np.float32,
                    )
                extrinsics = {}
                for row in extrinsic_rows:
                    frame_id = int(row[0])
                    camera_id = int(row[1])
                    extrinsics[frame_id, camera_id] = (
                        row[2:18].reshape(4, 4).astype(np.float32)
                    )
                for camera_id in (0, 1):
                    rgb_dir = variation_dir / "frames" / "rgb" / f"Camera_{camera_id}"
                    depth_dir = (
                        variation_dir / "frames" / "depth" / f"Camera_{camera_id}"
                    )
                    if not rgb_dir.is_dir() or not depth_dir.is_dir():
                        continue
                    rgb_frames = {
                        int(path.stem.split("_")[-1])
                        for path in rgb_dir.glob("rgb_*.jpg")
                    }
                    depth_frames = {
                        int(path.stem.split("_")[-1])
                        for path in depth_dir.glob("depth_*.png")
                    }
                    camera_frames = {
                        frame_id
                        for (frame_id, cam_id) in intrinsics
                        if cam_id == camera_id and (frame_id, camera_id) in extrinsics
                    }
                    frame_ids = tuple(sorted(rgb_frames & depth_frames & camera_frames))
                    if not frame_ids:
                        continue
                    sequence_name = (
                        f"{scene_name}/{variation_dir.name}/Camera_{camera_id}"
                    )
                    self.records.append(
                        (sequence_name, rgb_dir, depth_dir, camera_id, frame_ids)
                    )
                    self.camera_metadata[sequence_name] = (intrinsics, extrinsics)
        self.sequences = [record[0] for record in self.records]
        self.num_imgs = {record[0]: len(record[4]) for record in self.records}
        print(
            f"[VirtualKITTI2] Found {len(self.records)} {self.mode} camera sequences from {len(requested_scenes)} base scenes in {self.data_root}",
            flush=True,
        )

    def __len__(self):
        return len(self.records)

    def _sample_indices(self, frame_count, sample_count, rng):
        if sample_count > frame_count:
            return np.sort(rng.choice(frame_count, sample_count, replace=True)).tolist()
        stride = int(rng.choice(self.strides))
        maximum_start = frame_count - 1 - stride * (sample_count - 1)
        if maximum_start >= 0:
            start = int(rng.integers(0, maximum_start + 1))
            return (start + stride * np.arange(sample_count)).tolist()
        return np.sort(rng.choice(frame_count, sample_count, replace=False)).tolist()

    def _get_views(self, index, resolution, rng):
        sequence_name, rgb_dir, depth_dir, camera_id, frame_ids = self.records[index]
        local_indices = self._sample_indices(len(frame_ids), int(self.frame_num), rng)
        selected_frames = [frame_ids[i] for i in local_indices]
        self.this_views_info = {"sequence": sequence_name, "frames": selected_frames}
        intrinsics, extrinsics = self.camera_metadata[sequence_name]
        views = []
        for frame_id in selected_frames:
            image_path = rgb_dir / f"rgb_{frame_id:05d}.jpg"
            depth_path = depth_dir / f"depth_{frame_id:05d}.png"
            image = Image.open(image_path).convert("RGB")
            encoded_depth = cv2.imread(str(depth_path), cv2.IMREAD_ANYDEPTH)
            if encoded_depth is None:
                raise FileNotFoundError(depth_path)
            depth = encoded_depth.astype(np.float32) / 100.0
            depth[(encoded_depth == 0) | (encoded_depth == 65535)] = -1.0
            intrinsic = intrinsics[frame_id, camera_id].copy()
            world_to_camera = extrinsics[frame_id, camera_id]
            camera_to_world = np.linalg.inv(world_to_camera).astype(np.float32)
            image, depth, intrinsic = self._crop_resize_if_necessary(
                image, depth, intrinsic, resolution, rng=rng, info=str(image_path)
            )
            views.append(
                {
                    "img": image,
                    "depthmap": depth.astype(np.float32),
                    "camera_pose": camera_to_world,
                    "camera_intrinsics": intrinsic.astype(np.float32),
                    "dataset": self.dataset_label,
                    "label": sequence_name,
                    "instance": f"{frame_id:05d}",
                }
            )
        return views
