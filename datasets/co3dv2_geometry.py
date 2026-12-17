from __future__ import annotations
import fcntl
import gzip
import hashlib
import json
import sqlite3
from collections import OrderedDict, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
from datasets.base.camera_only_dataset import validate_opencv_camera
from datasets.co3dv2_camera import CO3DV2CameraDataset


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def decode_co3d_depth(path: Path, shape: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as image:
        encoded = np.asarray(image, dtype=np.uint16)
    if encoded.shape != tuple(shape):
        raise ValueError(
            f"CO3Dv2 depth/image shape mismatch: {path} ({encoded.shape} != {tuple(shape)})"
        )
    return (
        np.frombuffer(np.ascontiguousarray(encoded).tobytes(), dtype=np.float16)
        .astype(np.float32)
        .reshape(shape)
    )


class CO3DV2GeometryDataset(CO3DV2CameraDataset):

    def __init__(
        self,
        data_root,
        selection_manifest,
        verified_marker_root=None,
        require_verified_assets=True,
        geometry_index_path=None,
        **kwargs,
    ):
        if kwargs.get("mode", "train") != "train":
            raise ValueError(
                "The compact CO3Dv2 geometry installation contains the frozen training selection only"
            )
        data_root = Path(data_root)
        manifest_path = Path(selection_manifest)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema") != "real_geometry_install_plan_v1":
            raise ValueError("Wrong CO3Dv2 frozen selection manifest")
        raw_selection = manifest.get("co3d_training_sequences")
        if not isinstance(raw_selection, list) or not raw_selection:
            raise ValueError("CO3Dv2 frozen selection is empty or malformed")
        selection = []
        for row in raw_selection:
            if not isinstance(row, (list, tuple)) or len(row) != 2:
                raise ValueError("Malformed CO3Dv2 frozen sequence entry")
            category, sequence = (str(row[0]), str(row[1]))
            if not category or not sequence:
                raise ValueError("Empty CO3Dv2 frozen sequence entry")
            selection.append((category, sequence))
        if len(selection) != len(set(selection)):
            raise ValueError("Duplicate CO3Dv2 frozen sequence")
        expected_selection_hash = hashlib.sha256(
            json.dumps(selection, sort_keys=True).encode("utf-8")
        ).hexdigest()
        if manifest.get("co3d_selection_sha256") != expected_selection_hash:
            raise ValueError("CO3Dv2 frozen selection hash mismatch")
        camera_index = Path(
            kwargs.get("index_path") or data_root / ".camera_index_v1.sqlite3"
        )
        expected_camera_hash = str(manifest.get("co3d_index_sha256", ""))
        if require_verified_assets:
            if not camera_index.is_file():
                raise FileNotFoundError(camera_index)
            if _sha256(camera_index) != expected_camera_hash:
                raise ValueError("CO3Dv2 camera index changed after selection freeze")
        marker_root = (
            Path(verified_marker_root)
            if verified_marker_root is not None
            else manifest_path.parent / "verified_assets"
        )
        archives = manifest.get("co3d_archives")
        if require_verified_assets and (not isinstance(archives, list) or not archives):
            raise ValueError("CO3Dv2 archive provenance is absent")
        if require_verified_assets:
            marker_names = set()
            for archive in archives:
                if not isinstance(archive, dict):
                    raise ValueError("Malformed CO3Dv2 archive provenance")
                name = str(archive.get("name", ""))
                expected_archive_hash = str(archive.get("sha256", ""))
                if not name or Path(name).name != name or (not expected_archive_hash):
                    raise ValueError("Unsafe or incomplete CO3Dv2 archive provenance")
                if name in marker_names:
                    raise ValueError("Duplicate CO3Dv2 archive provenance")
                marker_names.add(name)
                marker_path = marker_root / f"{name}.json"
                if not marker_path.is_file():
                    raise FileNotFoundError(marker_path)
                marker = json.loads(marker_path.read_text(encoding="utf-8"))
                if (
                    marker.get("selection_sha256") != expected_selection_hash
                    or marker.get("archive_sha256") != expected_archive_hash
                ):
                    raise ValueError(f"CO3Dv2 verified asset marker drift: {name}")
        self.selection_manifest = manifest_path
        self.selection_sha256 = expected_selection_hash
        self.frozen_selection = frozenset(selection)
        self.geometry_index_path = (
            Path(geometry_index_path)
            if geometry_index_path is not None
            else data_root / ".geometry_index_v1.sqlite3"
        )
        self._geometry_connection = None
        self._geometry_frame_cache = None
        super().__init__(data_root=data_root, **kwargs)
        self.dataset_label = "CO3Dv2Geometry"
        requested_categories = set(self.categories)
        if not requested_categories.issubset({row[0] for row in selection}):
            raise ValueError(
                "Requested CO3Dv2 category is outside the frozen selection"
            )
        camera_records = {
            (str(category), str(sequence)): int(frame_count)
            for (category, sequence, frame_count) in self.records
        }
        self._update_geometry_index()
        connection = sqlite3.connect(self.geometry_index_path)
        try:
            placeholders = ",".join(("?" for _ in self.categories))
            all_records = connection.execute(
                f"\n                SELECT category, sequence_name, frame_count\n                FROM sequences\n                WHERE category IN ({placeholders})\n                ORDER BY category, sequence_name\n                ",
                self.categories,
            ).fetchall()
        finally:
            connection.close()
        required_count = max(self.min_frames, int(self.frame_num))
        records = []
        short_records = []
        for category, sequence, frame_count in all_records:
            key = (str(category), str(sequence))
            if key not in self.frozen_selection:
                raise ValueError(f"Unfrozen CO3Dv2 geometry sequence: {key}")
            camera_count = camera_records.get(key)
            if camera_count is None and frame_count >= required_count:
                raise ValueError(
                    f"CO3Dv2 geometry sequence is absent from frozen train camera split: {key}"
                )
            if camera_count is not None and int(frame_count) > camera_count:
                raise ValueError(
                    f"CO3Dv2 geometry has more frames than camera index: {key}"
                )
            target = records if int(frame_count) >= required_count else short_records
            target.append((str(category), str(sequence), int(frame_count)))
        if not records:
            raise RuntimeError("No frozen CO3Dv2 sequence has enough geometry frames")
        self.records = records
        self.short_records = tuple(short_records)
        self._frame_cache = None
        print(
            f"[CO3Dv2Geometry] Found {len(records)}/{len(all_records)} frozen training sequences with at least {required_count} RGB-D frames",
            flush=True,
        )

    def __getstate__(self):
        state = super().__getstate__()
        state["_geometry_connection"] = None
        state["_geometry_frame_cache"] = None
        return state

    def _update_geometry_index(self):
        self.geometry_index_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.geometry_index_path.with_suffix(
            self.geometry_index_path.suffix + ".lock"
        )
        with lock_path.open("a+") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            connection = sqlite3.connect(self.geometry_index_path)
            try:
                self._create_geometry_schema(connection)
                saved_hash = connection.execute(
                    "SELECT value FROM metadata WHERE key = 'selection_sha256'"
                ).fetchone()
                if saved_hash is not None and saved_hash[0] != self.selection_sha256:
                    with connection:
                        connection.execute("DELETE FROM categories")
                        connection.execute("DELETE FROM sequences")
                        connection.execute("DELETE FROM frames")
                        connection.execute("DELETE FROM metadata")
                with connection:
                    connection.execute(
                        "INSERT OR REPLACE INTO metadata VALUES (?, ?)",
                        ("selection_sha256", self.selection_sha256),
                    )
                for category in self.categories:
                    annotation_path = self._annotation_path(category)
                    if annotation_path is None:
                        raise FileNotFoundError(
                            f"Missing official CO3Dv2 frame annotations: {category}"
                        )
                    stat = annotation_path.stat()
                    indexed = connection.execute(
                        "\n                        SELECT size, mtime_ns, selection_sha256\n                        FROM categories WHERE category = ?\n                        ",
                        (category,),
                    ).fetchone()
                    signature = (stat.st_size, stat.st_mtime_ns, self.selection_sha256)
                    if indexed == signature:
                        continue
                    self._index_geometry_category(connection, category, annotation_path)
            finally:
                connection.close()

    @staticmethod
    def _create_geometry_schema(connection):
        connection.executescript(
            "\n            CREATE TABLE IF NOT EXISTS metadata (\n                key TEXT PRIMARY KEY,\n                value TEXT NOT NULL\n            );\n            CREATE TABLE IF NOT EXISTS categories (\n                category TEXT PRIMARY KEY,\n                size INTEGER NOT NULL,\n                mtime_ns INTEGER NOT NULL,\n                selection_sha256 TEXT NOT NULL\n            );\n            CREATE TABLE IF NOT EXISTS sequences (\n                category TEXT NOT NULL,\n                sequence_name TEXT NOT NULL,\n                frame_count INTEGER NOT NULL,\n                PRIMARY KEY (category, sequence_name)\n            );\n            CREATE TABLE IF NOT EXISTS frames (\n                category TEXT NOT NULL,\n                sequence_name TEXT NOT NULL,\n                ordinal INTEGER NOT NULL,\n                payload TEXT NOT NULL,\n                PRIMARY KEY (category, sequence_name, ordinal)\n            );\n            CREATE INDEX IF NOT EXISTS geometry_frames_by_sequence\n                ON frames(category, sequence_name, ordinal);\n            "
        )

    def _index_geometry_category(self, connection, category, annotation_path):
        selected = {
            sequence
            for (frozen_category, sequence) in self.frozen_selection
            if frozen_category == category
        }
        with gzip.open(annotation_path, "rt", encoding="utf-8") as handle:
            annotations = json.load(handle)
        if not isinstance(annotations, list):
            raise TypeError(f"Expected a list in {annotation_path}")
        grouped = defaultdict(list)
        for frame in annotations:
            sequence = str(frame.get("sequence_name", ""))
            if sequence not in selected:
                continue
            image = frame.get("image") or {}
            viewpoint = frame.get("viewpoint") or {}
            depth = frame.get("depth") or {}
            required_camera = ("R", "T", "focal_length", "principal_point")
            if not image.get("path") or not all(
                (key in viewpoint for key in required_camera)
            ):
                continue
            if not depth.get("path") or not depth.get("mask_path"):
                continue
            scale = float(depth.get("scale_adjustment", np.nan))
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError(
                    f"Invalid CO3Dv2 depth scale: {category}/{sequence}/{frame.get('frame_number')}"
                )
            object_mask = (frame.get("mask") or {}).get("path")
            grouped[sequence].append(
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
                    "depth_path": str(depth["path"]),
                    "depth_mask_path": str(depth["mask_path"]),
                    "depth_scale_adjustment": scale,
                    "object_mask_path": (
                        None if object_mask is None else str(object_mask)
                    ),
                }
            )
        missing = selected - grouped.keys()
        if missing:
            raise ValueError(
                f"{category}: {len(missing)} frozen sequences have no RGB-D camera frame"
            )
        with connection:
            connection.execute("DELETE FROM frames WHERE category = ?", (category,))
            connection.execute("DELETE FROM sequences WHERE category = ?", (category,))
            for sequence, frames in grouped.items():
                frames.sort(key=lambda item: item["frame_number"])
                numbers = [item["frame_number"] for item in frames]
                if len(numbers) != len(set(numbers)):
                    raise ValueError(
                        f"Duplicate CO3Dv2 frame number: {category}/{sequence}"
                    )
                connection.execute(
                    "INSERT INTO sequences VALUES (?, ?, ?)",
                    (category, sequence, len(frames)),
                )
                connection.executemany(
                    "INSERT INTO frames VALUES (?, ?, ?, ?)",
                    (
                        (category, sequence, ordinal, json.dumps(frame))
                        for (ordinal, frame) in enumerate(frames)
                    ),
                )
            stat = annotation_path.stat()
            connection.execute(
                "INSERT OR REPLACE INTO categories VALUES (?, ?, ?, ?)",
                (category, stat.st_size, stat.st_mtime_ns, self.selection_sha256),
            )

    def _get_geometry_connection(self):
        if self._geometry_connection is None:
            self._geometry_connection = sqlite3.connect(self.geometry_index_path)
        return self._geometry_connection

    def _resolve_asset(self, category, value):
        raw = Path(value)
        candidates = (
            [raw]
            if raw.is_absolute()
            else [self.data_root / raw, self.data_root / category / raw]
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(candidates[0])

    def _load_frames(self, category, sequence_name):
        key = (category, sequence_name)
        if self._geometry_frame_cache is None:
            self._geometry_frame_cache = OrderedDict()
        if key in self._geometry_frame_cache:
            frames = self._geometry_frame_cache.pop(key)
            self._geometry_frame_cache[key] = frames
            return frames
        rows = (
            self._get_geometry_connection()
            .execute(
                "\n            SELECT payload FROM frames\n            WHERE category = ? AND sequence_name = ?\n            ORDER BY ordinal\n            ",
                key,
            )
            .fetchall()
        )
        frames = []
        for row in rows:
            payload = json.loads(row[0])
            record = self._camera_record(category, payload)
            record.update(
                depth_path=self._resolve_asset(category, payload["depth_path"]),
                depth_mask_path=self._resolve_asset(
                    category, payload["depth_mask_path"]
                ),
                depth_scale_adjustment=float(payload["depth_scale_adjustment"]),
            )
            validate_opencv_camera(record["intrinsic"], record["camera_pose"])
            frames.append(record)
        expected = dict(
            (
                ((category_name, sequence), count)
                for (category_name, sequence, count) in self.records
            )
        ).get(key)
        if expected is not None and len(frames) != expected:
            raise ValueError(
                f"CO3Dv2 frozen geometry frame count changed: {key} ({len(frames)} != {expected})"
            )
        self._geometry_frame_cache[key] = frames
        while len(self._geometry_frame_cache) > self.max_cached_sequences:
            self._geometry_frame_cache.popitem(last=False)
        return frames

    def _make_geometry_view(self, record, resolution, rng, label):
        image_path = Path(record["image_path"])
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        if (width, height) != tuple(record["source_size"]):
            raise ValueError(f"CO3Dv2 RGB and annotation size differ: {image_path}")
        depth = decode_co3d_depth(record["depth_path"], (height, width))
        with Image.open(record["depth_mask_path"]) as mask_image:
            valid = np.asarray(mask_image.convert("L")) > 0
        if valid.shape != (height, width):
            raise ValueError(
                f"CO3Dv2 depth-mask/image shape mismatch: {record['depth_mask_path']}"
            )
        depth *= float(record["depth_scale_adjustment"])
        valid &= np.isfinite(depth) & (depth > 0)
        depth[~valid] = 0.0
        if not np.any(valid):
            raise ValueError(f"Empty CO3Dv2 valid depth: {record['depth_path']}")
        intrinsic = np.asarray(record["intrinsic"], dtype=np.float32).copy()
        image, depth, intrinsic = self._crop_resize_if_necessary(
            image,
            depth.astype(np.float32),
            intrinsic,
            resolution,
            rng=rng,
            info=str(image_path),
        )
        return {
            "img": image,
            "depthmap": depth.astype(np.float32),
            "camera_pose": np.asarray(record["camera_pose"], dtype=np.float32).copy(),
            "camera_intrinsics": intrinsic.astype(np.float32),
            "has_geometry": True,
            "dataset": self.dataset_label,
            "label": label,
            "instance": str(record["frame_id"]),
        }

    def _get_views(self, index, resolution, rng):
        category, sequence, _ = self.records[index]
        label = f"{category}/{sequence}"
        frames = self._load_frames(category, sequence)
        indices = self._sample_indices(len(frames), rng)
        self.this_views_info = {"sequence": label, "indices": indices.tolist()}
        return [
            self._make_geometry_view(frames[int(frame_index)], resolution, rng, label)
            for frame_index in indices
        ]
