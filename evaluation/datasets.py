"""Dataset-specific RGB, pose, metric depth and intrinsic readers."""

import gzip
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.linalg import rq

from . import scannetpp, rgbd
from .omega import eth3d
from .omega.metrics import pad_extrinsics


def read_sequence(dataset, root, auxiliary, name, selection):
    frames = selection["frames"]
    if dataset == "scannetpp":
        return scannetpp.read_scene(root, auxiliary, name, selection)
    if dataset == "bonn":
        return rgbd.bonn(root, name, selection)
    if dataset == "co3dv2":
        return co3dv2(root, auxiliary, name, frames)
    if dataset == "sevenscenes":
        return sevenscenes(root, auxiliary, name, frames)
    return READERS[dataset](root, name, frames)


def co3dv2(root, annotations, name, frames):
    category, sequence = name.split("/", 1)
    with gzip.open(annotations / (category + "_test.jgz"), "rt") as stream:
        records = json.load(stream)[sequence]
    by_name = {Path(r["filepath"]).name: r for r in records}
    images, poses = [], []
    for filename in frames:
        record = by_name[filename]
        images.append(root / record["filepath"])
        w2c = np.eye(4)
        w2c[:3, :3] = np.asarray(record["R"]).T
        w2c[:3, 3] = record["T"]
        w2c[:2] *= -1
        poses.append(np.linalg.inv(w2c))
    return images, np.stack(poses), None, None


def sevenscenes(root, dsac, name, frames):
    scene, seq = name.rsplit("_", 1)
    images = [root / scene / seq / f for f in frames]
    prefixes = [f.removesuffix(".color.png") for f in frames]
    poses = np.stack(
        [np.loadtxt(root / scene / seq / (stem + ".pose.txt")) for stem in prefixes]
    )
    directory = dsac / ("7scenes_" + scene) / "train/depth"
    compact = seq.replace("seq-", "seq")
    depths = [
        rgbd.read_png(directory / f"{compact}_{stem}.pose.depth.tiff", 1000.0)
        for stem in prefixes
    ]
    k = np.array([[525.0, 0.0, 320.0], [0.0, 525.0, 240.0], [0.0, 0.0, 1.0]])
    return images, poses, depths, np.repeat(k[None], len(images), axis=0)


def nrgbd(root, name, frames):
    scene = root / name

    def index(p):
        return re.search(r"(\d+)$", p.stem).group(1)

    paths = sorted((scene / "images").glob("*.png"), key=lambda p: int(index(p)))
    poses = np.loadtxt(scene / "poses.txt").reshape(-1, 4, 4) @ np.diag(
        [1.0, -1.0, -1.0, 1.0]
    )
    # A frame-only copy of the stream still uses the full zero-based pose file.
    by_name = {
        p.name: poses[i if len(poses) == len(paths) else int(index(p))]
        for i, p in enumerate(paths)
    }
    images = [scene / "images" / f for f in frames]
    focals = np.fromstring((scene / "focal.txt").read_text(), sep=" ")
    with Image.open(images[0]) as image:
        w, h = image.size
    k = np.array([[focals[0], 0.0, w / 2], [0.0, focals[-1], h / 2], [0.0, 0.0, 1.0]])
    depths = []
    for p in images:
        z = rgbd.read_png(scene / "depth" / f"depth{index(p)}.png", 1000.0)
        depths.append(np.where((z >= 0.001) & (z <= 10.0), z, 0.0))
    return (
        images,
        np.stack([by_name[f] for f in frames]),
        depths,
        np.repeat(k[None], len(images), axis=0),
    )


def decompose_projection_matrix(projection) -> tuple[np.ndarray, np.ndarray]:
    """Convert a 3x4 projection matrix into K and OpenCV c2w."""
    projection = np.asarray(projection, dtype=np.float64)
    if projection.shape != (3, 4):
        raise ValueError(f"Projection matrix must be 3x4, got {projection.shape}")

    intrinsic, rotation_w2c = rq(projection[:, :3])
    signs = np.sign(np.diag(intrinsic))
    signs[signs == 0] = 1
    correction = np.diag(signs)
    intrinsic = intrinsic @ correction
    rotation_w2c = correction @ rotation_w2c

    if np.linalg.det(rotation_w2c) < 0:
        raise ValueError("Projection matrix decomposes to a reflected camera rotation")
    intrinsic /= intrinsic[2, 2]

    _, _, right_transpose = np.linalg.svd(projection)
    center_homogeneous = right_transpose[-1]
    center_world = center_homogeneous[:3] / center_homogeneous[3]
    translation_w2c = -rotation_w2c @ center_world
    world_to_camera = np.eye(4)
    world_to_camera[:3, :3] = rotation_w2c
    world_to_camera[:3, 3] = translation_w2c
    camera_to_world = np.linalg.inv(world_to_camera)
    return intrinsic, camera_to_world


def dtu(root, name, frames):
    base = root / "extracted_v1"
    images = [base / "Rectified" / name / f for f in frames]
    calibration = base / "SampleSet/MVS Data/Calibration/cal18"
    poses = []
    for filename in frames:
        view = int(filename.split("_")[1])
        projection = np.loadtxt(calibration / f"pos_{view:03d}.txt")
        poses.append(decompose_projection_matrix(projection)[1])
    return images, np.stack(poses), None, None


def dycheck(root, name, frames):
    scene = root / name
    images = [scene / "rgb/2x" / f for f in frames]
    poses, depths = [], []
    for p in images:
        camera = json.loads((scene / "camera" / (p.stem + ".json")).read_text())
        pose = np.eye(4)
        pose[:3, :3] = np.asarray(camera["orientation"]).T
        pose[:3, 3] = camera["position"]
        poses.append(pose)
        depth = np.load(scene / "depth/2x" / (p.stem + ".npy")).squeeze()
        valid = np.isfinite(depth) & (depth > 0)
        median, q99 = np.quantile(depth[valid], [0.5, 0.99])
        if 0.02 <= median <= 10.0 and q99 <= 10.0:
            scale = 1.0
        elif 20.0 <= median <= 10000.0 and q99 <= 10000.0:
            scale = 0.001
        else:
            raise ValueError(f"Ambiguous DyCheck depth units at {p}")
        depths.append(np.where(valid, depth * scale, 0.0).astype(np.float32))
    return images, np.stack(poses), depths, None


def eth3d_scene(root, name, frames):
    """Read raw ETH3D or the prepared VGGT-Ω layout."""
    scene = root / name
    if not (scene / "frames.txt").is_file():
        return eth3d.read_scene(root, name, frames)
    names = (scene / "frames.txt").read_text().splitlines()
    with np.load(scene / "cameras.npz") as cameras:
        poses = np.linalg.inv(pad_extrinsics(cameras["extrinsics"]))
    images = [scene / "images" / f for f in frames]
    depths = []
    for image in images:
        path = scene / "depths" / (image.stem + ".npz")
        if path.is_file():
            with np.load(path) as archive:
                depths.append(archive["depth"].astype(np.float32))
        else:
            depths.append(np.load(path.with_suffix(".npy")).astype(np.float32))
    return images, poses[[names.index(f) for f in frames]], depths, None


READERS = {
    "tum": rgbd.tum,
    "nrgbd": nrgbd,
    "dtu": dtu,
    "dycheck": dycheck,
    "eth3d": eth3d_scene,
}
AUXILIARY = {
    "scannetpp": "scannetpp_official",
    "co3dv2": "co3dv2_annotations",
    "sevenscenes": "sevenscenes_depth",
}
