"""PointOdyssey clips with dense 3D motion targets (3D scene flow).

Every sample is a clip of `frame_num` frames with a random stride in `strides` and a query frame q.
Besides the usual view fields (img, depthmap, camera_pose, camera_intrinsics, then pts3d / valid_mask
added by BaseDataset), every view carries
    dp_gt     (H, W, 3)  displacement of frame q's pixels from time q to this view's time,
                         in the camera frame of q (row q is exactly 0)
    dp_valid  (H, W)     pixels of frame q that carry a ground-truth trajectory (same for all views)
    query_idx int        index of q within the clip
The targets come from PointOdyssey's 3D trajectories (`trajs_3d`), rasterized onto frame q's pixel
grid at their projection in frame q. Only trajectories that are visible in frame q and annotated as
valid in every frame of the clip are used.
"""
import glob
import os.path as osp
import zipfile

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from .base_dataset import BaseDataset


def _npz_member_shape(npz_path, key):
    """Shape of one .npz member, read from its .npy header only."""
    with zipfile.ZipFile(npz_path) as zf, zf.open(key + ".npy") as f:
        version = np.lib.format.read_magic(f)
        shape, _, _ = np.lib.format._read_array_header(f, version)
    return shape


class PointOdysseyDataset(BaseDataset):
    def __init__(
        self,
        data_root,
        strides=(1, 2, 3, 4, 5),
        min_num_trajs=16,
        min_num_images=24,
        min_traj_pixels=64,     # resample a clip with fewer ground-truth pixels
        z_max=10.0,             # depths beyond z_max are invalid
        query_idx=None,         # None: random query frame per clip; int: always this frame
        **kwargs,
    ):
        # Views must stay in temporal order (query_idx indexes them, the loss differentiates over
        # time) and all frames of a clip must share one crop, so no shuffling / random crops.
        kwargs.update(shuffle=False, aug_crop=False, aug_focal=False)
        super().__init__(**kwargs)
        self.dataset_label = "PointOdyssey"
        self.data_root = data_root
        self.strides = list(strides)
        self.min_traj_pixels = min_traj_pixels
        self.z_max = z_max
        self.query_idx = query_idx

        split_dir = osp.join(data_root, "train" if self.mode == "train" else "test")
        self.sequences, self.seq_meta = [], {}
        for seq_dir in tqdm(sorted(glob.glob(osp.join(split_dir, "*/"))), desc="[PointOdyssey] scanning"):
            seq = seq_dir.rstrip("/").split("/")[-1]
            anno_path = osp.join(seq_dir, "anno.npz")
            if not osp.isfile(anno_path):
                continue
            try:
                anno = np.load(anno_path, allow_pickle=True)
                intrinsics = anno["intrinsics"].astype(np.float32)
                extrinsics = anno["extrinsics"].astype(np.float32)   # world -> camera
                n_trajs = anno["visibs"].shape[1]
                # a few sequences ship trajs_3d as a 0-d placeholder; skip them
                if len(_npz_member_shape(anno_path, "trajs_3d")) != 3:
                    continue
            except (zipfile.BadZipFile, KeyError, OSError):
                continue
            n_frames = min(len(intrinsics), len(extrinsics))
            if n_frames < min_num_images or n_trajs < min_num_trajs:
                continue
            self.sequences.append(seq)
            self.seq_meta[seq] = dict(seq_dir=seq_dir, anno_path=anno_path, n_frames=n_frames,
                                      intrinsics=intrinsics[:n_frames], extrinsics=extrinsics[:n_frames])
        print(f"[PointOdyssey] {len(self.sequences)} sequences in {split_dir}", flush=True)

    def __len__(self):
        return len(self.sequences)

    def _sample_frames(self, n_frames, rng):
        feasible = [s for s in self.strides if (self.frame_num - 1) * s + 1 <= n_frames] or [1]
        stride = int(rng.choice(feasible))
        span = (self.frame_num - 1) * stride + 1
        start = int(rng.integers(0, n_frames - span + 1))
        return np.arange(start, start + span, stride)

    def _get_views(self, index, resolution, rng):
        seq = self.sequences[index]
        meta = self.seq_meta[seq]
        idxs = self._sample_frames(meta["n_frames"], rng)
        q = int(rng.integers(0, len(idxs)))   # drawn even when fixed, so the clip draw does not depend on it
        if self.query_idx is not None:
            q = int(self.query_idx)
        self.this_views_info = dict(scene=seq, idxs=idxs.tolist(), q=q)
        w2cs = meta["extrinsics"][idxs]

        views, Ks = [], []
        for j, fi in enumerate(idxs):
            rgb = np.array(Image.open(osp.join(meta["seq_dir"], "rgbs", "rgb_%05d.jpg" % fi)).convert("RGB"))
            depth16 = cv2.imread(osp.join(meta["seq_dir"], "depths", "depth_%05d.png" % fi), cv2.IMREAD_ANYDEPTH)
            depth = np.nan_to_num(depth16.astype(np.float32) / 65535.0 * 1000.0, nan=0.0, posinf=0.0, neginf=0.0)
            if self.z_max is not None:
                depth[depth > self.z_max] = -1
            if depth.shape != rgb.shape[:2]:
                depth = np.array(Image.fromarray(depth).resize(rgb.shape[1::-1], resample=Image.NEAREST))
            rgb, depth, K = self._crop_resize_if_necessary(rgb, depth, meta["intrinsics"][idxs[j]].copy(),
                                                           resolution, rng=rng, info=seq)
            Ks.append(K.astype(np.float32))
            views.append(dict(img=rgb, depthmap=depth, camera_pose=np.linalg.inv(w2cs[j]).astype(np.float32),
                              camera_intrinsics=K.astype(np.float32), dataset=self.dataset_label, label=seq,
                              instance=str(fi)))

        W, H = views[0]["img"].size
        dp, dp_valid = self._motion_targets(meta["anno_path"], idxs, q, w2cs, Ks[q], H, W)
        if dp_valid.sum() < self.min_traj_pixels:
            raise ValueError(f"only {int(dp_valid.sum())} trajectory pixels")
        for j, view in enumerate(views):
            view.update(dp_gt=dp[j], dp_valid=dp_valid, query_idx=q)
        return views

    def _motion_targets(self, anno_path, idxs, q, w2cs, K_q, H, W):
        """Rasterize the trajectories onto frame q's grid -> dp (F, H, W, 3), dp_valid (H, W)."""
        anno = np.load(anno_path, allow_pickle=True)
        trajs = anno["trajs_3d"][idxs].astype(np.float32)          # (F, N, 3) world
        keep = anno["visibs"][idxs][q].astype(bool)
        if "valids" in anno.files:
            valids = anno["valids"][idxs].astype(bool)
            keep &= valids.all(axis=0)

        F = len(idxs)
        dp = np.zeros((F, H, W, 3), dtype=np.float32)
        dp_valid = np.zeros((H, W), dtype=bool)
        if not keep.any():
            return dp, dp_valid

        R, t = w2cs[q][:3, :3], w2cs[q][:3, 3]
        Xq = np.einsum("ij,fnj->fni", R, trajs[:, keep]) + t      # (F, Nv, 3) in camera q
        z = Xq[q, :, 2]
        in_front = z > 1e-6
        z = np.where(in_front, z, 1.0)
        px = np.rint(K_q[0, 0] * Xq[q, :, 0] / z + K_q[0, 2]).astype(np.int64)
        py = np.rint(K_q[1, 1] * Xq[q, :, 1] / z + K_q[1, 2]).astype(np.int64)
        ok = in_front & (px >= 0) & (px < W) & (py >= 0) & (py < H)
        if not ok.any():
            return dp, dp_valid

        disp = Xq[:, ok] - Xq[q:q + 1, ok]                           # displacement from time q
        dp[:, py[ok], px[ok]] = np.nan_to_num(disp, nan=0.0, posinf=0.0, neginf=0.0)
        dp_valid[py[ok], px[ok]] = True
        return dp, dp_valid
