import json
from pathlib import Path
import h5py
import numpy as np
from PIL import Image
from datasets.co3dv2_geometry import CO3DV2GeometryDataset
from datasets.dl3dv_camera import DL3DVCameraDataset
from datasets.sampling import SampledMixture

MAX_REFERENCE = 4096


def pack_reference(xy, xyz, rng):
    xy, xyz = (np.asarray(xy, np.float32), np.asarray(xyz, np.float32))
    if len(xy) < 32:
        raise ValueError(f"Only {len(xy)} usable reference points after crop")
    if len(xy) > MAX_REFERENCE:
        selection = np.sort(rng.choice(len(xy), MAX_REFERENCE, replace=False))
        xy, xyz = (xy[selection], xyz[selection])
    valid = np.zeros(MAX_REFERENCE, bool)
    out_xy, out_xyz = (
        np.zeros((MAX_REFERENCE, 2), np.float32),
        np.zeros((MAX_REFERENCE, 3), np.float32),
    )
    valid[: len(xy)] = True
    out_xy[: len(xy)], out_xyz[: len(xy)] = (xy, xyz)
    return dict(
        scale_xy=out_xy,
        scale_xyz=out_xyz,
        scale_valid=valid,
        has_scale_reference=True,
        supervise_geometry=False,
    )


def transform_pixels(xy_zero_index, original_k, cropped_k):
    affine = np.asarray(cropped_k, np.float64) @ np.linalg.inv(
        np.asarray(original_k, np.float64)
    )
    return (np.c_[xy_zero_index, np.ones(len(xy_zero_index))] @ affine.T)[:, :2]


class SparseDL3DV(DL3DVCameraDataset):

    def _load_frames(self, record):
        frames = super()._load_frames(record)
        reference = self.references[record[0]]
        allowed = set(
            json.loads(Path(reference["validation_file"]).read_text())[
                "usable_rgb_names"
            ]
        )
        return [f for f in frames if Path(f["image_path"]).name in allowed]

    def _make_camera_view(self, record, resolution, rng, label):
        view = super()._make_camera_view(record, resolution, rng, label)
        with h5py.File(self.references[label]["sparse_depth_file"], "r") as handle:
            group = handle["frames"][Path(record["image_path"]).stem]
            width, height = map(int, group.attrs["rgb_size"])
            xy = group["xy_rgb"][:] - 0.5
            xyz = group["local_xyz"][:]
        old_k = np.asarray(record["intrinsic"]).copy()
        old_k[0] *= width / record["source_size"][0]
        old_k[1] *= height / record["source_size"][1]
        xy = transform_pixels(xy, old_k, view["camera_intrinsics"])
        w, h = view["img"].size
        valid = (
            np.isfinite(xyz).all(-1)
            & (xyz[:, 2] > 0)
            & (xy[:, 0] >= 0)
            & (xy[:, 0] <= w - 1)
            & (xy[:, 1] >= 0)
            & (xy[:, 1] <= h - 1)
        )
        view.update(pack_reference(xy[valid], xyz[valid], rng))
        return view


class ScaleCO3DV2(CO3DV2GeometryDataset):

    def _load_frames(self, category, sequence_name):
        frames = super()._load_frames(category, sequence_name)
        if frames and frames[0].get("scale_mask_checked", False):
            return frames
        usable = []
        for frame in frames:
            with Image.open(frame["depth_mask_path"]) as mask:
                keep = np.count_nonzero(np.asarray(mask.convert("L"))) >= 32
            if keep:
                usable.append(dict(frame, scale_mask_checked=True))
        if len(usable) < 24:
            raise ValueError(
                f"CO3Dv2 sequence has only {len(usable)} usable scale-reference frames"
            )
        self._geometry_frame_cache[category, sequence_name] = usable
        return usable

    def _make_geometry_view(self, record, resolution, rng, label):
        view = super()._make_geometry_view(record, resolution, rng, label)
        depth, k = (view["depthmap"], view["camera_intrinsics"])
        y, x = np.nonzero(np.isfinite(depth) & (depth > 0))
        xy = np.c_[x, y].astype(np.float32)
        rays = np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(k).T
        xyz = rays * depth[y, x, None]
        view.update(pack_reference(xy, xyz, rng))
        view["has_geometry"] = False
        view["dataset"] = "CO3Dv2"
        return view


class TrainingDataset(SampledMixture):

    def __getitem__(self, key):
        views = super().__getitem__(key)
        for v in views:
            v.setdefault("supervise_geometry", bool(v["has_geometry"]))
            v.setdefault("has_scale_reference", bool(v["has_geometry"]))
            v.setdefault("scale_xy", np.zeros((MAX_REFERENCE, 2), np.float32))
            v.setdefault("scale_xyz", np.zeros((MAX_REFERENCE, 3), np.float32))
            v.setdefault("scale_valid", np.zeros(MAX_REFERENCE, bool))
            if not v["has_scale_reference"]:
                raise ValueError(
                    "Missing scale reference; camera-scale fallback is forbidden"
                )
        return views
