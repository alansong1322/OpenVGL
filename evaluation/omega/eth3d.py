"""ETH3D calibration and depth registration adapted from VGGT-Ω eval/prepare.py."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Camera:
    model: str
    width: int
    height: int
    parameters: np.ndarray

    def __post_init__(self):
        if self.model == "SIMPLE_PINHOLE":
            self.fx = self.fy = float(self.parameters[0])
            self.cx, self.cy = map(float, self.parameters[1:3])
            self.distortion = np.zeros(0)
        elif self.model in {"PINHOLE", "THIN_PRISM_FISHEYE"}:
            self.fx, self.fy, self.cx, self.cy = map(float, self.parameters[:4])
            self.distortion = self.parameters[4:].astype(np.float64)
        else:
            raise ValueError(f"unsupported COLMAP camera model: {self.model}")

    @property
    def intrinsic(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )


def _read_colmap_cameras(path: Path) -> dict[int, Camera]:
    cameras = {}
    for line in path.read_text().splitlines():
        parts = line.strip().split()
        if not parts or parts[0].startswith("#"):
            continue
        cameras[int(parts[0])] = Camera(
            parts[1],
            int(parts[2]),
            int(parts[3]),
            np.asarray([float(value) for value in parts[4:]]),
        )
    return cameras


def _read_colmap_images(path: Path) -> dict[str, dict]:
    lines = [
        line.strip()
        for line in path.read_text().splitlines()
        if not line.lstrip().startswith("#")
    ]
    images = {}
    for line in lines[::2]:
        parts = line.split()
        qw, qx, qy, qz = map(float, parts[1:5])
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = np.array(
            [
                [
                    1 - 2 * (qy * qy + qz * qz),
                    2 * (qx * qy - qz * qw),
                    2 * (qx * qz + qy * qw),
                ],
                [
                    2 * (qx * qy + qz * qw),
                    1 - 2 * (qx * qx + qz * qz),
                    2 * (qy * qz - qx * qw),
                ],
                [
                    2 * (qx * qz - qy * qw),
                    2 * (qy * qz + qx * qw),
                    1 - 2 * (qx * qx + qy * qy),
                ],
            ]
        )
        matrix[:3, 3] = np.asarray([float(value) for value in parts[5:8]])
        images[parts[9]] = {"camera_id": int(parts[8]), "extrinsic": matrix}
    return images


def _project_fisheye(points: np.ndarray, camera: Camera) -> np.ndarray:
    if camera.model != "THIN_PRISM_FISHEYE" or len(camera.distortion) != 8:
        raise ValueError(f"expected THIN_PRISM_FISHEYE, got {camera.model}")
    k1, k2, p1, p2, k3, k4, sx1, sy1 = camera.distortion
    u = points[..., 0] / points[..., 2]
    v = points[..., 1] / points[..., 2]
    radius = np.hypot(u, v)
    scale = np.where(radius > 1e-12, np.arctan(radius) / np.maximum(radius, 1e-12), 1.0)
    u, v = u * scale, v * scale
    u2, v2 = u * u, v * v
    rho2 = u2 + v2
    radial = rho2 * (k1 + rho2 * (k2 + rho2 * (k3 + rho2 * k4)))
    du = u * radial + 2 * p1 * u * v + p2 * (rho2 + 2 * u2) + sx1 * rho2
    dv = v * radial + 2 * p2 * u * v + p1 * (rho2 + 2 * v2) + sy1 * rho2
    return np.stack(
        [camera.fx * (u + du) + camera.cx, camera.fy * (v + dv) + camera.cy],
        axis=-1,
    )


def _undistort_depth(
    raw: np.ndarray, distorted: Camera, undistorted: Camera
) -> np.ndarray:
    x, y = np.meshgrid(
        np.arange(undistorted.width) + 0.5,
        np.arange(undistorted.height) + 0.5,
        indexing="xy",
    )
    rays = np.stack(
        [
            (x - undistorted.cx) / undistorted.fx,
            (y - undistorted.cy) / undistorted.fy,
            np.ones_like(x),
        ],
        axis=-1,
    )
    pixels = _project_fisheye(rays, distorted)
    columns = np.floor(pixels[..., 0]).astype(np.int64)
    rows = np.floor(pixels[..., 1]).astype(np.int64)
    mask = (
        (columns >= 0)
        & (columns < distorted.width)
        & (rows >= 0)
        & (rows < distorted.height)
    )
    output = np.zeros((undistorted.height, undistorted.width), dtype=np.float32)
    output[mask] = raw[rows[mask], columns[mask]]
    return output


def read_scene(root, name, frames):
    scene = root / name

    def calibration(suffix):
        path = scene / ("dslr_calibration_" + suffix)
        cameras = _read_colmap_cameras(path / "cameras.txt")
        images = _read_colmap_images(path / "images.txt")
        return cameras, {Path(key).stem: entry for key, entry in images.items()}

    raw_cameras, raw_images = calibration("jpg")
    cameras, images = calibration("undistorted")
    paths, poses, depths = [], [], []
    for filename in frames:
        stem = Path(filename).stem
        record = images[stem]
        camera = cameras[record["camera_id"]]
        original = raw_cameras[raw_images[stem]["camera_id"]]
        paths.append(scene / "images/dslr_images_undistorted" / filename)
        poses.append(np.linalg.inv(record["extrinsic"]))
        raw = np.fromfile(
            scene / "ground_truth_depth/dslr_images" / filename, dtype=np.float32
        )
        raw = raw.reshape(original.height, original.width)
        raw = np.where(np.isfinite(raw), raw, 0.0)
        depths.append(_undistort_depth(raw, original, camera))
    return paths, np.stack(poses), depths, None
