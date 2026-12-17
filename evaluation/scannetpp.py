"""ScanNet++ undistorted DSLR frames, processed camera poses and metric depths."""

import json
from pathlib import Path

import numpy as np
from PIL import Image


def read_scene(root, official_root, name, selection):
    base = root / name / "dslr_undistort"
    names = selection["frames"]
    images = [base / "images" / filename for filename in names]
    cameras = json.loads((base / "cameras.json").read_text())
    extrinsics = {frame["image_name"]: frame for frame in cameras["extrinsics"]}
    poses = []
    for filename in names:
        frame = extrinsics[filename]
        # Convert the processed row-vector convention to OpenCV world-to-camera.
        w2c = np.eye(4)
        w2c[:3, :3] = np.asarray(frame["R"]).T
        w2c[:3, 3] = frame["T"]
        w2c[:2] *= -1
        poses.append(np.linalg.inv(w2c))

    if not selection["dense"]:
        return images, np.stack(poses), None, None

    calibration = (
        official_root / "data" / name / "dslr/nerfstudio/transforms_undistorted.json"
    )
    metadata = json.loads(calibration.read_text())
    frames = {
        Path(row["file_path"]).name: row
        for key in ("frames", "test_frames")
        for row in metadata.get(key, [])
    }
    depths, intrinsics = [], []
    for image in images:
        with Image.open(base / "depths" / (image.stem + ".png")) as png:
            depth = np.asarray(png, dtype=np.float32) / 1000.0
        intr = {**metadata, **frames[image.name]}
        sx, sy = depth.shape[1] / intr["w"], depth.shape[0] / intr["h"]
        intrinsics.append(
            [
                [sx * intr["fl_x"], 0.0, sx * intr["cx"]],
                [0.0, sy * intr["fl_y"], sy * intr["cy"]],
                [0.0, 0.0, 1.0],
            ]
        )
        depths.append(depth)
    return images, np.stack(poses), depths, np.asarray(intrinsics)
