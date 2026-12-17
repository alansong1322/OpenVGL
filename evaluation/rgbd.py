"""Temporal association and camera calibration for Bonn and TUM RGB-D."""

import bisect
from pathlib import Path

import numpy as np
from PIL import Image


def read_png(path, divisor):
    with Image.open(path) as image:
        return np.asarray(image, dtype=np.float32) / divisor


BONN_INTRINSIC = np.array(
    [
        [542.822841, 0.0, 315.593520],
        [0.0, 542.576870, 237.756098],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
BONN_MARKER_TO_SENSOR = np.array(
    [
        [1.0157, 0.1828, -0.2389, 0.0113],
        [0.0009, -0.8431, -0.6413, -0.0098],
        [-0.3009, 0.6147, -0.8085, 0.0111],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
BONN_ROS_CONVERSION = np.array(
    [
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def _quaternion_matrix(qx, qy, qz, qw) -> np.ndarray:
    quaternion = np.asarray([qw, qx, qy, qz], dtype=np.float64)
    norm = np.linalg.norm(quaternion)
    if norm == 0:
        raise ValueError("zero-length Bonn pose quaternion")
    w, x, y, z = quaternion / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def bonn_camera_to_world(values) -> np.ndarray:
    """Convert one Bonn mocap row to the calibrated RGB camera frame."""
    tx, ty, tz, qx, qy, qz, qw = [float(value) for value in values]
    marker_pose = np.eye(4, dtype=np.float64)
    marker_pose[:3, :3] = _quaternion_matrix(qx, qy, qz, qw)
    marker_pose[:3, 3] = [tx, ty, tz]
    pose = (
        np.linalg.inv(BONN_ROS_CONVERSION)
        @ marker_pose
        @ BONN_ROS_CONVERSION
        @ BONN_MARKER_TO_SENSOR
    )
    # The released marker-to-sensor calibration contains a small uniform
    # scale. Preserve its translated camera center, but project the linear
    # block back to SO(3) before using it as a camera pose.
    left, _, right_transpose = np.linalg.svd(pose[:3, :3])
    rotation = left @ right_transpose
    if np.linalg.det(rotation) < 0:
        left[:, -1] *= -1
        rotation = left @ right_transpose
    pose[:3, :3] = rotation
    return pose


def bonn(root, name, selection):
    """Use the paired depth filenames and pose rows from the 110-frame export."""
    scene = root / name
    images = [scene / "rgb_110" / f for f in selection["frames"]]
    track = np.loadtxt(scene / "groundtruth_110.txt", ndmin=2)
    if "pose_indices" in selection:
        chosen = selection["pose_indices"]
        depths = [scene / "depth_110" / f for f in selection["depth_frames"]]
    else:
        # Custom RGB selections use the full export, aligned by row.
        rgb = sorted((scene / "rgb_110").glob("*.png"))
        depth = sorted((scene / "depth_110").glob("*.png"))
        if not len(rgb) == len(depth) == len(track):
            raise ValueError(f"{name}: expected aligned Bonn RGB, depth and pose rows")
        chosen = [rgb.index(p) for p in images]
        depths = [depth[i] for i in chosen]
    return (
        images,
        np.stack([bonn_camera_to_world(track[i, 1:]) for i in chosen]),
        [read_png(p, 5000.0) for p in depths],
        np.repeat(BONN_INTRINSIC[None], len(images), axis=0),
    )


def interpolate_pose(stamp, poses, max_gap=0.04, max_endpoint_distance=0.02):
    """Interpolate the camera-to-world transform at the RGB timestamp."""
    stamps = [row[0] for row in poses]
    right = bisect.bisect_left(stamps, stamp)
    if right < len(stamps) and stamps[right] == stamp:
        payload = np.asarray(poses[right][1], dtype=float)
        translation, quaternion = payload[:3], payload[3:]
        gap = 0.0
    else:
        if right == 0 or right == len(stamps):
            raise ValueError(
                "RGB time outside usable GT range; extrapolation forbidden"
            )
        left = right - 1
        gap = stamps[right] - stamps[left]
        if (
            gap > max_gap
            or max(stamp - stamps[left], stamps[right] - stamp) > max_endpoint_distance
        ):
            raise ValueError("GT interpolation gap exceeds allowed timestamp distances")
        alpha = (stamp - stamps[left]) / gap
        a, b = (
            np.asarray(poses[left][1], dtype=float),
            np.asarray(poses[right][1], dtype=float),
        )
        translation = (1 - alpha) * a[:3] + alpha * b[:3]
        qa, qb = a[3:] / np.linalg.norm(a[3:]), b[3:] / np.linalg.norm(b[3:])
        cosine = float(np.dot(qa, qb))
        if cosine < 0:
            qb, cosine = -qb, -cosine
        if cosine > 0.9995:
            quaternion = (1 - alpha) * qa + alpha * qb
        else:
            angle = np.arccos(np.clip(cosine, -1, 1))
            quaternion = (
                np.sin((1 - alpha) * angle) * qa + np.sin(alpha * angle) * qb
            ) / np.sin(angle)
    x, y, z, w = quaternion / np.linalg.norm(quaternion)
    matrix = np.eye(4)
    matrix[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    matrix[:3, 3] = translation
    return matrix, gap


def _rows(path):
    rows = []
    for line in path.read_text().splitlines():
        fields = line.partition("#")[0].split()
        if fields:
            rows.append((float(fields[0]), fields[1:]))
    return sorted(rows)


def tum(root, name, frames):
    scene = root / name
    depth = _rows(scene / "depth.txt")
    depth_times = [row[0] for row in depth]
    gt = {}
    for stamp, fields in _rows(scene / "groundtruth.txt"):
        gt.setdefault(stamp, set()).add(tuple(map(float, fields)))
    poses = [(t, next(iter(rows))) for t, rows in gt.items() if len(rows) == 1]
    stamps = [t for t, _ in poses]
    pairs, used = {}, set()
    for stamp, (image,) in _rows(scene / "rgb.txt"):
        i = bisect.bisect_left(depth_times, stamp)
        j = min(
            (j for j in (i - 1, i) if 0 <= j < len(depth_times)),
            key=lambda j: abs(stamp - depth_times[j]),
        )
        if j in used or abs(depth_times[j] - stamp) > 0.02:
            continue
        r = bisect.bisect_left(stamps, stamp)
        exact = r < len(stamps) and stamp == stamps[r]
        if not exact and not (
            0 < r < len(stamps)
            and stamps[r] - stamps[r - 1] <= 0.04
            and max(stamp - stamps[r - 1], stamps[r] - stamp) <= 0.02
        ):
            continue
        used.add(j)
        pairs[Path(image).name] = (stamp, scene / image, scene / depth[j][1][0])
    selected = [pairs[frame] for frame in frames]
    k = (
        [[535.4, 0.0, 320.1], [0.0, 539.2, 247.6], [0.0, 0.0, 1.0]]
        if "freiburg3_" in name
        else [[525.0, 0.0, 319.5], [0.0, 525.0, 239.5], [0.0, 0.0, 1.0]]
    )
    return (
        [rgb for _, rgb, _ in selected],
        np.stack([interpolate_pose(t, poses)[0] for t, _, _ in selected]),
        [read_png(d, 5000.0) for _, _, d in selected],
        np.repeat(np.array(k)[None], len(frames), axis=0),
    )
