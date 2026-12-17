from __future__ import annotations
import json
from collections import OrderedDict
from pathlib import Path
from datasets.base.camera_only_dataset import CameraOnlyDataset, load_nerfstudio_frames


class ScanNetPPCameraDataset(CameraOnlyDataset):

    def __init__(
        self,
        data_root,
        split_files=None,
        image_split=None,
        require_complete_scene=True,
        max_cached_scenes=16,
        render_marker_root=None,
        **kwargs,
    ):
        del render_marker_root
        kwargs.setdefault("shuffle", kwargs.get("mode", "train") == "train")
        super().__init__(**kwargs)
        self.dataset_label = "ScanNet++"
        self.data_root = Path(data_root)
        self.max_cached_scenes = int(max_cached_scenes)
        self._frame_cache = None
        if self.mode not in {"train", "test"}:
            raise ValueError(f"Unsupported mode: {self.mode!r}")
        if not self.data_root.is_dir():
            raise FileNotFoundError(self.data_root)
        defaults = {
            "train": self.data_root / "splits" / "nvs_sem_train.txt",
            "test": self.data_root / "splits" / "nvs_sem_val.txt",
        }
        if split_files:
            defaults.update({key: Path(value) for (key, value) in split_files.items()})
        split_path = defaults[self.mode]
        if not split_path.is_file():
            raise FileNotFoundError(split_path)
        self.image_split = image_split or ("train" if self.mode == "train" else "test")
        scene_names = [
            line.strip()
            for line in split_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and (not line.lstrip().startswith("#"))
        ]
        records = []
        for scene_name in scene_names:
            dslr = self.data_root / "data" / scene_name / "dslr"
            transforms = dslr / "nerfstudio" / "transforms_undistorted.json"
            image_dir = dslr / "resized_undistorted_images"
            frame_lists = dslr / "train_test_lists.json"
            colmap_dir = dslr / "colmap"
            required = [transforms, image_dir, frame_lists]
            if require_complete_scene:
                required.append(colmap_dir)
            if not all((path.exists() for path in required)):
                continue
            allowed_names = self._read_allowed_names(frame_lists)
            frame_count = self._count_available_frames(
                transforms, image_dir, allowed_names
            )
            if frame_count >= max(self.min_frames, int(self.frame_num)):
                records.append(
                    (
                        scene_name,
                        str(transforms),
                        str(image_dir),
                        tuple(sorted(allowed_names)),
                        frame_count,
                    )
                )
        self.records = records
        print(
            f"[ScanNet++] Found {len(records)} {self.mode} DSLR scenes in {self.data_root}",
            flush=True,
        )

    def _read_allowed_names(self, path):
        with path.open(encoding="utf-8") as handle:
            values = json.load(handle)
        aliases = {
            "train": ("train", "train_images", "train_filenames"),
            "test": ("test", "test_images", "test_filenames"),
        }
        for key in aliases.get(self.image_split, (self.image_split,)):
            selected = values.get(key)
            if selected is not None:
                return {Path(str(value)).name for value in selected}
        raise KeyError(
            f"No {self.image_split!r} image list in {path}; available keys={sorted(values)}"
        )

    @staticmethod
    def _count_available_frames(transforms, image_dir, allowed_names):
        with transforms.open(encoding="utf-8") as handle:
            frames = json.load(handle).get("frames", [])
        names = {path.name for path in image_dir.iterdir() if path.is_file()}
        return sum(
            (
                Path(str(frame.get("file_path", ""))).name in allowed_names & names
                for frame in frames
            )
        )

    def __len__(self):
        return len(self.records)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_frame_cache"] = None
        return state

    def _load_frames(self, record):
        scene_name, transforms, image_dir, allowed, _ = record
        if self._frame_cache is None:
            self._frame_cache = OrderedDict()
        if scene_name in self._frame_cache:
            frames = self._frame_cache.pop(scene_name)
            self._frame_cache[scene_name] = frames
            return frames
        frames = load_nerfstudio_frames(
            Path(transforms), [Path(image_dir)], allowed_names=set(allowed)
        )
        self._frame_cache[scene_name] = frames
        while len(self._frame_cache) > self.max_cached_scenes:
            self._frame_cache.popitem(last=False)
        return frames

    def _get_views(self, index, resolution, rng):
        record = self.records[index]
        scene_name = record[0]
        frames = self._load_frames(record)
        indices = self._sample_indices(len(frames), rng)
        self.this_views_info = {"scene": scene_name, "indices": indices.tolist()}
        return [
            self._make_camera_view(frames[int(i)], resolution, rng, scene_name)
            for i in indices
        ]
