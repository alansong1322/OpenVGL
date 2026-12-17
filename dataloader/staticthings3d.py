"""StaticThings3D image pairs (2D optical flow and covisibility).

Every sample is one curated image pair of a sequence, drawn from the DUSt3R pair list
(`staticthings_pairs.npy`). Ground-truth flow and covisibility are not stored: they are computed on the
GPU from the depth maps and camera poses of the two views (tasks/flow2d/flow_gt.py).

Expected layout (data_preparation/staticthings3d/README.md):
    <data_root>/annotations/<SEQ>.json        per-image R, T (OpenCV world -> camera), intrinsics in pixels
    <data_root>/images/<SEQ>/<FFFF>_<cam>_{clean,final}.jpg
    <data_root>/depths/<SEQ>/<FFFF>_<cam>.exr
    <data_root>/staticthings_pairs.npy        (or `pairs_path`)
SEQ = TRAIN_{A,B,C}_{0000..0749}. The dataset has no official split: `split` holds out a deterministic
`val_fraction` of the sequences (2% -> 45 of 2250 with the defaults).

The pair, its direction and the render are drawn from the global `numpy` / `random` state, in the same
order as in the original experiments, so evaluation with `dataloader.seed_worker_globals` sees exactly
the same pairs.
"""
import json
import os
import os.path as osp
import random

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")   # must be set before cv2 is imported

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from tqdm import tqdm  # noqa: E402

from .base_dataset import BaseDataset  # noqa: E402

CAMERAS = {b"l": "left", b"r": "right"}


class StaticThings3DDataset(BaseDataset):
    def __init__(
        self,
        data_root,
        pairs_path=None,        # default: <data_root>/staticthings_pairs.npy
        split="train",          # train / val / all
        val_fraction=0.02,
        split_seed=42,
        max_depth=200.0,        # depths >= max_depth (background) are invalid
        **kwargs,
    ):
        kwargs.setdefault("frame_num", 2)
        super().__init__(**kwargs)
        assert self.frame_num == 2, "StaticThings3DDataset yields image pairs"
        self.dataset_label = "StaticThings3D"
        self.data_root = data_root
        self.max_depth = max_depth

        # curated pairs, grouped by sequence (sequences in order of first appearance)
        pairs_path = pairs_path or osp.join(data_root, "staticthings_pairs.npy")
        pairs_by_seq = {}
        for scene, seq, cam1, im1, cam2, im2 in np.load(pairs_path):
            name = f"TRAIN_{scene.decode('ascii')}_{seq:04d}"
            pairs_by_seq.setdefault(name, []).append((f"{im1:04d}_{CAMERAS[cam1]}", f"{im2:04d}_{CAMERAS[cam2]}"))
        sequences = list(pairs_by_seq)

        # deterministic sequence-level split
        if split != "all":
            order = np.random.default_rng(split_seed).permutation(len(sequences))
            num_val = max(1, int(round(len(sequences) * val_fraction)))
            keep = {"train": order[num_val:], "val": order[:num_val]}[split]
            sequences = [sequences[i] for i in sorted(keep.tolist())]

        self.sequences, self.images, self.pairs = [], {}, {}
        num_pairs = 0
        for name in tqdm(sequences, desc="[StaticThings3D] reading annotations"):
            with open(osp.join(data_root, "annotations", f"{name}.json")) as f:
                anno = json.load(f)
            index = {img: i for i, img in enumerate(anno["image_names"])}
            pairs = np.array([(index[a], index[b]) for a, b in pairs_by_seq[name] if a in index and b in index])
            if len(pairs) == 0:
                continue
            self.sequences.append(name)
            self.images[name] = [dict(name=img, R=anno[img]["R"], T=anno[img]["T"],
                                      focal=anno[img]["focal_length"], pp=anno[img]["principal_point"])
                                 for img in anno["image_names"]]
            self.pairs[name] = pairs
            num_pairs += len(pairs)
        print(f"[StaticThings3D] split={split}: {len(self.sequences)} sequences, {num_pairs} pairs", flush=True)

    def __len__(self):
        return len(self.sequences)

    def _get_views(self, index, resolution, rng):
        name = self.sequences[index]
        pairs = self.pairs[name]
        np.random.choice(len(self.images[name]), 2, replace=False)   # unused; keeps the original sequence of draws
        pair = pairs[np.random.randint(0, len(pairs))].astype(int)
        if random.random() < 0.5:
            pair = pair[::-1]
        render = random.choice(["clean", "final"])
        self.this_views_info = dict(scene=name, idxs=pair.tolist(), render=render)

        views = []
        for i in pair:
            img = self.images[name][int(i)]
            rgb = np.array(Image.open(osp.join(self.data_root, "images", name, f"{img['name']}_{render}.jpg")).convert("RGB"))
            depth = cv2.imread(osp.join(self.data_root, "depths", name, f"{img['name']}.exr"), cv2.IMREAD_ANYDEPTH)
            depth = np.nan_to_num(np.asarray(depth, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            depth[depth >= self.max_depth] = -1
            if depth.shape != rgb.shape[:2]:
                depth = np.array(Image.fromarray(depth).resize(rgb.shape[1::-1], resample=Image.NEAREST))

            K = np.array([[img["focal"][0], 0, img["pp"][0]], [0, img["focal"][1], img["pp"][1]], [0, 0, 1]],
                         dtype=np.float32)
            w2c = np.eye(4, dtype=np.float32)
            w2c[:3, :3] = np.array(img["R"], dtype=np.float32)
            w2c[:3, 3] = np.array(img["T"], dtype=np.float32)

            rgb, depth, K = self._crop_resize_if_necessary(rgb, depth, K, resolution, rng=rng, info=name)
            views.append(dict(img=rgb, depthmap=depth, camera_pose=np.linalg.inv(w2c).astype(np.float32),
                              camera_intrinsics=K.astype(np.float32), dataset=self.dataset_label, label=name,
                              instance=img["name"]))
        return views
