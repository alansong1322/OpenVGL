"""Matterport3D (v1, undistorted pinhole images) multi-view dataset.

One item = one region (room). Panoramas are assigned to regions with
house_segmentations/panorama_to_region.txt (unassigned panoramas are dropped) and every image of a
panorama belongs to its region. Views are drawn from a random anchor; each next view is a random
unused image that overlaps (iiv IoU >= min_overlap) an already picked one, so the views form a
connected, co-visible set.

Splits follow the official benchmark (niessner/Matterport, tasks/benchmark/scenes_*.txt):
training uses every scan not in VAL_SCENES / TEST_SCENES; evaluation uses the val or test scenes.
In evaluation mode the frames of a region depend only on (eval_seed, region), so every run sees the
same views. See data_preparation/README.md for the expected directory layout.
"""
import os
import os.path as osp
import zlib

import numpy as np
from PIL import Image, ImageFile
from tqdm import tqdm

from .base_dataset import BaseDataset

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True

# per-scan folders this loader reads
REQUIRED_PARTS = (
    "undistorted_camera_parameters",
    "undistorted_color_images",
    "undistorted_depth_images",
    "image_overlap_data",
    "house_segmentations",
)

DEPTH_SCALE = 4000.0   # undistorted depth PNGs are uint16 in units of 0.25 mm

# Matterport camera frame is OpenGL-like (x right, y up, looking down -z); right-multiplying the
# cam2world pose by this flips it to OpenCV.
OPENGL_TO_OPENCV = np.diag([1.0, -1.0, -1.0, 1.0])

VAL_SCENES = [
    "2azQ1b91cZZ", "8194nk5LbLH", "EU6Fwq7SyZv", "oLBMNvg9in8", "QUCTc6BB5sX",
    "TbHJrupSAjP", "X7HyMhZNoso", "pLe4wQe7qrG", "x8F5xyUWy9e", "Z6MFQCViBuw",
    "zsNo4HB9uLZ",
]
TEST_SCENES = [
    "2t7WUuJeko7", "5ZKStnWn8Zo", "ARNzJeq3xxb", "fzynW3qQPVF", "jtcxE69GiFV",
    "pa4otMbVnkk", "q9vSo1VnCiC", "rqfALeAoiTq", "UwV83HsGsw3", "wc2JMjhGNzB",
    "WYY7iVyf5p8", "YFuZgdQ5vWj", "yqstnuAEVhm", "YVUC4YcDtcY", "gxdoqLR6rwA",
    "gYvKGZ5eRqb", "RPmz2sHmrrY", "Vt2qJdWjCF2",
]


def parse_undistorted_conf(conf_path):
    """Parse <scan>.conf: each `intrinsics_matrix` line applies to the `scan` lines that follow it;
    `scan <depth.png> <color.jpg> <4x4 cam2world>`. Line order = image index of image_overlap_data."""
    frames, K = [], None
    with open(conf_path) as f:
        for line in f:
            tok = line.split()
            if not tok:
                continue
            if tok[0] == "intrinsics_matrix":
                K = np.array(tok[1:10], dtype=np.float32).reshape(3, 3)
            elif tok[0] == "scan":
                frames.append({
                    "depth_name": tok[1],
                    "image_name": tok[2],
                    "K": K,
                    "c2w": np.array(tok[3:19], dtype=np.float64).reshape(4, 4),
                })
    return frames


def parse_overlap(overlap_path, num_imgs, min_overlap):
    """Parse <scan>_iiv.txt (`II i j iou ...`) into per-image neighbour arrays (iou >= min_overlap)."""
    neighbors = [[] for _ in range(num_imgs)]
    with open(overlap_path) as f:
        for line in f:
            if not line.startswith("II "):
                continue
            tok = line.split()
            i, j, iou = int(tok[1]), int(tok[2]), float(tok[3])
            if i != j and iou >= min_overlap and i < num_imgs and j < num_imgs:
                neighbors[i].append(j)
    return [np.array(n, dtype=np.int32) for n in neighbors]


def parse_pano_to_region(path):
    """Parse panorama_to_region.txt into {panorama uuid: region index} (-1 = no region)."""
    pano_to_region = {}
    with open(path) as f:
        for line in f:
            tok = line.split()
            if len(tok) >= 3:
                pano_to_region[tok[1]] = int(tok[2])
    return pano_to_region


class Matterport3DDataset(BaseDataset):
    def __init__(
        self,
        data_root,
        eval_split='test',   # evaluation modes: 'val' | 'test' | 'all' (val + test)
        min_overlap=0.1,     # iiv IoU threshold for two images to count as overlapping
        min_images=None,     # drop regions with fewer images; None -> frame_num
        eval_seed=0,         # seeds the per-region frame draw in evaluation mode
        verbose=False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        assert eval_split in ('val', 'test', 'all'), f"unknown eval_split '{eval_split}'"
        self.dataset_label = 'Matterport3D'
        self.data_root = data_root
        self.eval_seed = eval_seed
        min_images = self.frame_num if min_images is None else min_images

        if self.mode == 'train':
            held_out = set(VAL_SCENES + TEST_SCENES)
            scan_names = sorted(s for s in os.listdir(data_root)
                                if osp.isdir(osp.join(data_root, s)) and s not in held_out)
        else:
            scan_names = sorted({'val': VAL_SCENES, 'test': TEST_SCENES,
                                 'all': VAL_SCENES + TEST_SCENES}[eval_split])

        self.all_data, self.num_imgs, self.neighbors, self.scan_map = {}, {}, {}, {}
        num_scans = 0
        for scan in tqdm(scan_names, disable=not verbose, desc='[Matterport3D] scanning scans'):
            scan_dir = osp.join(data_root, scan)
            missing = [p for p in REQUIRED_PARTS if not osp.isdir(osp.join(scan_dir, p))]
            if missing:
                print(f'[Matterport3D] {scan} is missing {missing}, skipping', flush=True)
                continue
            num_scans += 1

            frames = parse_undistorted_conf(osp.join(scan_dir, "undistorted_camera_parameters", f"{scan}.conf"))
            neighbors = parse_overlap(osp.join(scan_dir, "image_overlap_data", f"{scan}_iiv.txt"),
                                      len(frames), min_overlap)
            pano_to_region = parse_pano_to_region(
                osp.join(scan_dir, "house_segmentations", "panorama_to_region.txt"))

            # group frames by region, dropping unassigned panoramas and broken poses
            region_frames = {}
            for i, frame in enumerate(frames):
                region = pano_to_region.get(frame["image_name"].split("_")[0], -1)   # <pano>_i<cam>_<yaw>.jpg
                if region < 0:
                    continue
                det = np.linalg.det(frame["c2w"][:3, :3])
                if not (np.isfinite(frame["c2w"]).all() and 0.99 < det < 1.01):
                    continue
                region_frames.setdefault(region, []).append(i)

            for region, members in sorted(region_frames.items()):
                if len(members) < min_images:
                    continue
                remap = np.full(len(frames), -1, dtype=np.int32)   # scan index -> index within region
                remap[members] = np.arange(len(members))
                data, nbrs = [], []
                for i in members:
                    frame = frames[i]
                    data.append({
                        "image_path": osp.join(scan, "undistorted_color_images", frame["image_name"]),
                        "depth_path": osp.join(scan, "undistorted_depth_images", frame["depth_name"]),
                        "K": frame["K"],
                        "c2w": (frame["c2w"] @ OPENGL_TO_OPENCV).astype(np.float32),
                    })
                    n = remap[neighbors[i]]
                    nbrs.append(n[n >= 0])
                seq_name = f"{scan}_region{region}"
                self.all_data[seq_name] = data
                self.num_imgs[seq_name] = len(data)
                self.neighbors[seq_name] = nbrs
                self.scan_map[seq_name] = scan

        self.sequences = list(self.all_data.keys())
        print(f'[Matterport3D] {self.mode}: {len(self.sequences)} regions from {num_scans} scans in {data_root}',
              flush=True)

    def __len__(self):
        return len(self.sequences)

    def _sample_connected(self, scene, rng):
        """Grow a co-visible frame set from a random anchor over the overlap graph."""
        num_imgs = self.num_imgs[scene]
        neighbors = self.neighbors[scene]
        replace = num_imgs < self.frame_num

        idxs = [int(rng.integers(num_imgs))]
        for _ in range(self.frame_num - 1):
            # neighbours of a random already-picked frame, then of any picked frame
            cand = neighbors[idxs[int(rng.integers(len(idxs)))]]
            if not replace:
                cand = cand[~np.isin(cand, idxs)]
            if len(cand) == 0:
                cand = np.unique(np.concatenate([neighbors[i] for i in idxs]))
                if not replace:
                    cand = cand[~np.isin(cand, idxs)]
            if len(cand) == 0:   # overlap graph exhausted: any unused frame
                cand = np.arange(num_imgs)
                if not replace:
                    cand = cand[~np.isin(cand, idxs)]
            idxs.append(int(rng.choice(cand)))
        return np.array(idxs)

    def _get_views(self, index, resolution, rng):
        scene = self.sequences[index]
        if self.mode != 'train':
            # evaluation frames (and the view shuffle in BaseDataset.__getitem__) depend only on
            # (eval_seed, region), not on the stateful per-worker rng
            rng = self._rng = np.random.default_rng([self.eval_seed, 0, zlib.crc32(scene.encode())])
        data = self.all_data[scene]
        idxs = self._sample_connected(scene, rng)
        self.this_views_info = dict(scene=(self.scan_map[scene], scene), idxs=idxs)

        views = []
        for idx in idxs:
            frame = data[idx]
            impath = osp.join(self.data_root, frame["image_path"])
            rgb_image = np.array(Image.open(impath).convert("RGB"))
            depthmap = np.array(Image.open(osp.join(self.data_root, frame["depth_path"]))).astype(np.float32)
            depthmap = np.nan_to_num(depthmap / DEPTH_SCALE, nan=0.0, posinf=0.0, neginf=0.0)
            if rgb_image.shape[:2] != depthmap.shape[:2]:
                h, w = rgb_image.shape[:2]
                depthmap = np.array(Image.fromarray(depthmap).resize((w, h), resample=Image.NEAREST)).astype(np.float32)

            rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                rgb_image, depthmap, frame["K"].copy(), resolution, rng=rng, info=impath)
            views.append(dict(
                img=rgb_image,
                depthmap=depthmap.astype(np.float32),
                camera_pose=frame["c2w"].astype(np.float32),
                camera_intrinsics=intrinsics.astype(np.float32),
                dataset=self.dataset_label,
                label=scene,
                instance=str(idx),
            ))
        return views
