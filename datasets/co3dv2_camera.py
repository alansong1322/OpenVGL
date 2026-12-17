from __future__ import annotations
import fcntl
import gzip
import hashlib
import json
import sqlite3
from collections import OrderedDict, defaultdict
from pathlib import Path
import numpy as np
from datasets.base.camera_only_dataset import CameraOnlyDataset, validate_opencv_camera

DEFAULT_CATEGORIES = (
    "car",
    "bicycle",
    "motorcycle",
    "laptop",
    "hydrant",
    "toyplane",
    "microwave",
    "baseballbat",
)


class CO3DV2CameraDataset(CameraOnlyDataset):

    def __init__(
        self,
        data_root,
        categories=DEFAULT_CATEGORIES,
        test_fraction=0.1,
        split_seed=42,
        require_category_markers=True,
        index_path=None,
        max_cached_sequences=64,
        selection_manifest=None,
        verified_marker_root=None,
        **kwargs,
    ):
        del selection_manifest, verified_marker_root
        kwargs.setdefault("shuffle", kwargs.get("mode", "train") == "train")
        super().__init__(**kwargs)
        self.dataset_label = "CO3Dv2"
        self.data_root = Path(data_root)
        self.categories = tuple((str(value) for value in categories))
        self.test_fraction = float(test_fraction)
        self.split_seed = int(split_seed)
        self.require_category_markers = bool(require_category_markers)
        self.index_path = (
            Path(index_path)
            if index_path
            else self.data_root / ".camera_index_v1.sqlite3"
        )
        self.max_cached_sequences = int(max_cached_sequences)
        self._connection = None
        self._frame_cache = None
        if self.mode not in {"train", "test"}:
            raise ValueError(f"Unsupported mode: {self.mode!r}")
        if not self.categories:
            raise ValueError("At least one CO3Dv2 category is required")
        if not 0.0 < self.test_fraction < 1.0:
            raise ValueError(f"Invalid test_fraction: {self.test_fraction}")
        if not self.data_root.is_dir():
            raise FileNotFoundError(self.data_root)
        self._update_index()
        connection = sqlite3.connect(self.index_path)
        try:
            category_placeholders = ",".join(("?" for _ in self.categories))
            self.records = connection.execute(
                f"\n                SELECT category, sequence_name, frame_count\n                FROM sequences\n                WHERE split = ? AND frame_count >= ?\n                  AND category IN ({category_placeholders})\n                ORDER BY category, sequence_name\n                ",
                (
                    self.mode,
                    max(self.min_frames, int(self.frame_num)),
                    *self.categories,
                ),
            ).fetchall()
        finally:
            connection.close()
        print(
            f"[CO3Dv2] Found {len(self.records)} {self.mode} RGB camera sequences from {len(self.categories)} selected categories in {self.data_root}",
            flush=True,
        )

    def __len__(self):
        return len(self.records)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_connection"] = None
        state["_frame_cache"] = None
        return state

    def _annotation_path(self, category):
        candidates = (
            self.data_root / category / "frame_annotations.jgz",
            self.data_root / f"{category}_frame_annotations.jgz",
            self.data_root / category / "set_lists" / "frame_annotations.jgz",
        )
        for path in candidates:
            if path.is_file():
                return path
        return None

    def _category_ready(self, category):
        if not self.require_category_markers:
            return True
        candidates = (
            self.data_root / ".markers" / f"{category}.done",
            self.data_root / "markers" / f"{category}.done",
        )
        return any((path.is_file() for path in candidates))

    def _update_index(self):
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.index_path.with_suffix(self.index_path.suffix + ".lock")
        with lock_path.open("a+") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            connection = sqlite3.connect(self.index_path)
            try:
                self._create_schema(connection)
                for category in self.categories:
                    if not self._category_ready(category):
                        continue
                    annotation_path = self._annotation_path(category)
                    if annotation_path is None:
                        continue
                    stat = annotation_path.stat()
                    indexed = connection.execute(
                        "SELECT size, mtime_ns FROM categories WHERE category = ?",
                        (category,),
                    ).fetchone()
                    signature = (stat.st_size, stat.st_mtime_ns)
                    if indexed == signature:
                        continue
                    self._index_category(connection, category, annotation_path)
            finally:
                connection.close()

    @staticmethod
    def _create_schema(connection):
        connection.executescript(
            "\n            CREATE TABLE IF NOT EXISTS categories (\n                category TEXT PRIMARY KEY,\n                size INTEGER NOT NULL,\n                mtime_ns INTEGER NOT NULL\n            );\n            CREATE TABLE IF NOT EXISTS sequences (\n                category TEXT NOT NULL,\n                sequence_name TEXT NOT NULL,\n                frame_count INTEGER NOT NULL,\n                split TEXT NOT NULL,\n                PRIMARY KEY (category, sequence_name)\n            );\n            CREATE TABLE IF NOT EXISTS frames (\n                category TEXT NOT NULL,\n                sequence_name TEXT NOT NULL,\n                ordinal INTEGER NOT NULL,\n                payload TEXT NOT NULL,\n                PRIMARY KEY (category, sequence_name, ordinal)\n            );\n            CREATE INDEX IF NOT EXISTS frames_by_sequence\n                ON frames(category, sequence_name, ordinal);\n            "
        )

    def _index_category(self, connection, category, annotation_path):
        with gzip.open(annotation_path, "rt", encoding="utf-8") as handle:
            annotations = json.load(handle)
        if not isinstance(annotations, list):
            raise TypeError(
                f"Expected a list in {annotation_path}, got {type(annotations).__name__}"
            )
        grouped = defaultdict(list)
        for frame in annotations:
            sequence_name = frame.get("sequence_name")
            image = frame.get("image") or {}
            viewpoint = frame.get("viewpoint") or {}
            if not sequence_name or not image.get("path"):
                continue
            required = ("R", "T", "focal_length", "principal_point")
            if not all((key in viewpoint for key in required)):
                continue
            grouped[str(sequence_name)].append(
                {
                    "frame_number": int(frame.get("frame_number", 0)),
                    "image_path": str(image["path"]),
                    "image_size": image.get("size"),
                    "R": viewpoint["R"],
                    "T": viewpoint["T"],
                    "focal_length": viewpoint["focal_length"],
                    "principal_point": viewpoint["principal_point"],
                    "intrinsics_format": viewpoint.get(
                        "intrinsics_format", "ndc_isotropic"
                    ),
                }
            )
        with connection:
            connection.execute("DELETE FROM frames WHERE category = ?", (category,))
            connection.execute("DELETE FROM sequences WHERE category = ?", (category,))
            for sequence_name, frames in grouped.items():
                frames.sort(key=lambda item: item["frame_number"])
                label = f"{category}/{sequence_name}"
                split = self._partition(label)
                connection.execute(
                    "INSERT INTO sequences VALUES (?, ?, ?, ?)",
                    (category, sequence_name, len(frames), split),
                )
                connection.executemany(
                    "INSERT INTO frames VALUES (?, ?, ?, ?)",
                    (
                        (category, sequence_name, ordinal, json.dumps(frame))
                        for (ordinal, frame) in enumerate(frames)
                    ),
                )
            stat = annotation_path.stat()
            connection.execute(
                "INSERT OR REPLACE INTO categories VALUES (?, ?, ?)",
                (category, stat.st_size, stat.st_mtime_ns),
            )

    def _partition(self, label):
        digest = hashlib.sha256(f"{self.split_seed}:{label}".encode("utf-8")).digest()
        fraction = int.from_bytes(digest[:8], "big") / 2**64
        return "test" if fraction < self.test_fraction else "train"

    def _get_connection(self):
        if self._connection is None:
            self._connection = sqlite3.connect(self.index_path)
        return self._connection

    def _load_frames(self, category, sequence_name):
        key = (category, sequence_name)
        if self._frame_cache is None:
            self._frame_cache = OrderedDict()
        if key in self._frame_cache:
            frames = self._frame_cache.pop(key)
            self._frame_cache[key] = frames
            return frames
        rows = (
            self._get_connection()
            .execute(
                "\n            SELECT payload FROM frames\n            WHERE category = ? AND sequence_name = ?\n            ORDER BY ordinal\n            ",
                key,
            )
            .fetchall()
        )
        frames = [self._camera_record(category, json.loads(row[0])) for row in rows]
        self._frame_cache[key] = frames
        while len(self._frame_cache) > self.max_cached_sequences:
            self._frame_cache.popitem(last=False)
        return frames

    def _camera_record(self, category, frame):
        image_path = Path(frame["image_path"])
        if not image_path.is_absolute():
            direct = self.data_root / image_path
            nested = self.data_root / category / image_path
            image_path = direct if direct.is_file() else nested
        image_size = frame.get("image_size")
        if image_size and len(image_size) == 2:
            height, width = map(int, image_size)
        else:
            from PIL import Image

            with Image.open(image_path) as image:
                width, height = image.size
        intrinsic = self._pixel_intrinsics(
            width,
            height,
            frame["focal_length"],
            frame["principal_point"],
            frame["intrinsics_format"],
        )
        camera_pose = self._opencv_c2w(frame["R"], frame["T"])
        validate_opencv_camera(intrinsic, camera_pose)
        return {
            "image_path": image_path,
            "intrinsic": intrinsic,
            "camera_pose": camera_pose,
            "source_size": (width, height),
            "frame_id": str(frame["frame_number"]),
        }

    @staticmethod
    def _pixel_intrinsics(width, height, focal, principal, format_name):
        focal = np.asarray(focal, dtype=np.float64)
        principal = np.asarray(principal, dtype=np.float64)
        if format_name == "ndc_isotropic":
            scale_x = scale_y = min(width, height) / 2.0
        elif format_name in {"ndc_norm_image_bounds", "ndc_norm_image_bounds_legacy"}:
            scale_x, scale_y = (width / 2.0, height / 2.0)
        else:
            raise ValueError(f"Unsupported CO3D intrinsics format: {format_name}")
        return np.array(
            [
                [focal[0] * scale_x, 0.0, width / 2.0 - principal[0] * scale_x],
                [0.0, focal[1] * scale_y, height / 2.0 - principal[1] * scale_y],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _opencv_c2w(rotation, translation):
        rotation = np.asarray(rotation, dtype=np.float64)
        translation = np.asarray(translation, dtype=np.float64)
        axis_flip = np.diag([-1.0, -1.0, 1.0])
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :3] = axis_flip @ rotation.T
        w2c[:3, 3] = axis_flip @ translation
        return np.linalg.inv(w2c).astype(np.float32)

    def _get_views(self, index, resolution, rng):
        category, sequence_name, _ = self.records[index]
        label = f"{category}/{sequence_name}"
        frames = self._load_frames(category, sequence_name)
        indices = self._sample_indices(len(frames), rng)
        self.this_views_info = {"sequence": label, "indices": indices.tolist()}
        return [
            self._make_camera_view(frames[int(i)], resolution, rng, label)
            for i in indices
        ]
