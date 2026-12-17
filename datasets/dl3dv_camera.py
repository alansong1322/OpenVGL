from __future__ import annotations
import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from datasets.base.camera_only_dataset import CameraOnlyDataset, load_nerfstudio_frames


class DL3DVCameraDataset(CameraOnlyDataset):

    def __init__(
        self,
        data_root,
        subsets=("1K", "2K", "3K", "4K", "5K", "6K", "7K", "8K"),
        test_fraction=0.05,
        split_seed=42,
        require_subset_markers=True,
        max_cached_scenes=32,
        **kwargs,
    ):
        kwargs.setdefault("shuffle", kwargs.get("mode", "train") == "train")
        super().__init__(**kwargs)
        self.dataset_label = "DL3DV-10K"
        self.data_root = Path(data_root)
        self.test_fraction = float(test_fraction)
        self.split_seed = int(split_seed)
        self.max_cached_scenes = int(max_cached_scenes)
        self._frame_cache = None
        if self.mode not in {"train", "test"}:
            raise ValueError(f"Unsupported mode: {self.mode!r}")
        if not 0.0 < self.test_fraction < 1.0:
            raise ValueError(f"Invalid test_fraction: {self.test_fraction}")
        if not self.data_root.is_dir():
            raise FileNotFoundError(self.data_root)
        records = []
        for subset in subsets:
            subset_root = self.data_root / str(subset)
            marker = self.data_root / ".markers" / f"{subset}.done"
            if require_subset_markers and (not marker.is_file()):
                continue
            if not subset_root.is_dir():
                continue
            for scene_dir in sorted(
                (path for path in subset_root.iterdir() if path.is_dir())
            ):
                transforms = scene_dir / "transforms.json"
                image_dir = scene_dir / "images_8"
                if not transforms.is_file() or not image_dir.is_dir():
                    continue
                frame_count = self._count_frames(transforms, image_dir)
                if frame_count < max(self.min_frames, int(self.frame_num)):
                    continue
                label = f"{subset}/{scene_dir.name}"
                if self._partition(label) != self.mode:
                    continue
                records.append((label, str(transforms), str(image_dir), frame_count))
        self.records = records
        print(
            f"[DL3DV-10K] Found {len(records)} {self.mode} 480P scenes in {self.data_root}",
            flush=True,
        )

    def _partition(self, label):
        digest = hashlib.sha256(f"{self.split_seed}:{label}".encode("utf-8")).digest()
        fraction = int.from_bytes(digest[:8], "big") / 2**64
        return "test" if fraction < self.test_fraction else "train"

    @staticmethod
    def _count_frames(transforms, image_dir):
        with transforms.open(encoding="utf-8") as handle:
            metadata = json.load(handle)
        names = {path.name for path in image_dir.iterdir() if path.is_file()}
        return sum(
            (
                Path(str(frame.get("file_path", ""))).name in names
                for frame in metadata.get("frames", [])
            )
        )

    def __len__(self):
        return len(self.records)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_frame_cache"] = None
        return state

    def _load_frames(self, record):
        label, transforms, image_dir, _ = record
        if self._frame_cache is None:
            self._frame_cache = OrderedDict()
        if label in self._frame_cache:
            frames = self._frame_cache.pop(label)
            self._frame_cache[label] = frames
            return frames
        frames = load_nerfstudio_frames(Path(transforms), [Path(image_dir)])
        self._frame_cache[label] = frames
        while len(self._frame_cache) > self.max_cached_scenes:
            self._frame_cache.popitem(last=False)
        return frames

    def _get_views(self, index, resolution, rng):
        record = self.records[index]
        label = record[0]
        frames = self._load_frames(record)
        indices = self._sample_indices(len(frames), rng)
        self.this_views_info = {"scene": label, "indices": indices.tolist()}
        return [
            self._make_camera_view(frames[int(i)], resolution, rng, label)
            for i in indices
        ]
