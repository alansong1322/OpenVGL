from __future__ import annotations
import json
from datetime import datetime, timezone
import os
from pathlib import Path
import tempfile
import numpy as np
from PIL import Image

WIDTH = 768
HEIGHT = 512
NEAR = 0.05
FAR = 20.0
MIN_VALID_FRAMES = 24
OPENGL_TO_OPENCV = np.diag([1.0, -1.0, -1.0, 1.0])


def scaled_camera(metadata, width=WIDTH, height=HEIGHT):
    source_width = int(metadata["w"])
    source_height = int(metadata["h"])
    if source_width <= 0 or source_height <= 0:
        raise ValueError("Invalid ScanNet++ camera dimensions")
    scale_x = width / source_width
    scale_y = height / source_height
    if not np.isclose(scale_x, scale_y, rtol=0, atol=1e-09):
        raise ValueError(
            f"Requested grid {width}x{height} changes aspect ratio from {source_width}x{source_height}"
        )
    if metadata.get("camera_model") != "PINHOLE":
        raise ValueError("Rendered training depth requires undistorted PINHOLE cameras")
    distortion = [float(metadata.get(key, 0.0)) for key in ("k1", "k2", "k3", "k4")]
    if not np.allclose(distortion, 0.0, atol=1e-12):
        raise ValueError("Undistorted ScanNet++ camera has nonzero distortion")
    return dict(
        width=int(width),
        height=int(height),
        fx=float(metadata["fl_x"]) * scale_x,
        fy=float(metadata["fl_y"]) * scale_y,
        cx=float(metadata["cx"]) * scale_x,
        cy=float(metadata["cy"]) * scale_y,
    )


def world_to_camera(transform_matrix):
    c2w = np.asarray(transform_matrix, dtype=np.float64)
    if c2w.shape != (4, 4) or not np.isfinite(c2w).all():
        raise ValueError("Malformed ScanNet++ camera transform")
    c2w = c2w @ OPENGL_TO_OPENCV
    rotation = c2w[:3, :3]
    if np.max(np.abs(rotation.T @ rotation - np.eye(3))) > 0.002 or not np.isclose(
        np.linalg.det(rotation), 1.0, atol=0.002
    ):
        raise ValueError("Nonrigid ScanNet++ camera transform")
    return np.linalg.inv(c2w).astype(np.float32)


def quaternion_rotation(qw, qx, qy, qz):
    quaternion = np.asarray([qw, qx, qy, qz], dtype=np.float64)
    norm = np.linalg.norm(quaternion)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("Malformed COLMAP quaternion")
    w, x, y, z = quaternion / norm
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def colmap_world_to_cameras(path, image_names):
    wanted = set(image_names)
    result = {}
    expect_image = True
    with path.open() as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            if not expect_image:
                expect_image = True
                continue
            expect_image = False
            fields = line.split()
            if len(fields) != 10:
                raise ValueError("Malformed COLMAP images.txt image record")
            name = fields[9]
            if name not in wanted:
                continue
            pose = np.eye(4, dtype=np.float32)
            pose[:3, :3] = quaternion_rotation(*(float(value) for value in fields[1:5]))
            pose[:3, 3] = [float(value) for value in fields[5:8]]
            result[name] = pose
    missing = wanted - result.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} official COLMAP camera poses")
    return result


def selected_frames(metadata, stems):
    stems = set(stems)
    rows = []
    seen = set()
    for frame in metadata.get("frames", []):
        name = Path(str(frame.get("file_path", ""))).name
        stem = Path(name).stem
        if stem not in stems:
            continue
        if stem in seen:
            raise ValueError(f"Duplicate ScanNet++ frame stem: {stem}")
        seen.add(stem)
        rows.append((stem, name, frame))
    missing = stems - seen
    if missing:
        raise ValueError(f"Missing {len(missing)} frozen ScanNet++ training frames")
    return rows


def apply_validity_mask(depth, path):
    with Image.open(path) as image:
        mask = np.asarray(
            image.convert("L").resize(
                (depth.shape[1], depth.shape[0]), Image.Resampling.NEAREST
            )
        )
    result = np.asarray(depth).copy()
    result[mask != 255] = 0
    return result


def save_depth_atomic(path, depth_metres):
    depth = np.asarray(depth_metres, dtype=np.float32)
    if depth.shape != (HEIGHT, WIDTH) or not np.isfinite(depth).all():
        raise ValueError("Renderer returned an invalid depth grid")
    millimetres = np.rint(np.clip(depth * 1000.0, 0, 65535)).astype(np.uint16)
    temporary = None
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=".depth-", suffix=".png", delete=False
        ) as handle:
            temporary = Path(handle.name)
        Image.fromarray(millimetres).save(temporary, format="PNG", compress_level=1)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return millimetres


def valid_existing_depth(path):
    try:
        with Image.open(path) as image:
            array = np.asarray(image)
        return (
            array.shape == (HEIGHT, WIDTH)
            and array.dtype == np.uint16
            and bool(array.max())
        )
    except Exception:
        return False


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def render_scene(row, renderpy, data_root):
    scene = row["scene"]
    scene_root = data_root / "data" / scene
    dslr = scene_root / "dslr"
    mesh = scene_root / "scans" / "mesh_aligned_0.05.ply"
    transforms = dslr / "nerfstudio" / "transforms_undistorted.json"
    metadata = json.loads(transforms.read_text())
    camera = scaled_camera(metadata)
    frames = selected_frames(metadata, row["mask_stems"])
    cameras = colmap_world_to_cameras(
        dslr / "colmap" / "images.txt", [image_name for (_, image_name, _) in frames]
    )
    image_root = dslr / "resized_undistorted_images"
    mask_root = dslr / "resized_undistorted_masks"
    output_root = dslr / "rendered_depth_768x512"
    engine = renderpy.Render()
    engine.setupMesh(str(mesh))
    engine.setupCamera(
        camera["height"],
        camera["width"],
        camera["fx"],
        camera["fy"],
        camera["cx"],
        camera["cy"],
        "PINHOLE",
        np.empty((0,), dtype=np.float64),
    )
    rendered = reused = valid_pixels = retained = 0
    excluded_frames = []
    for stem, image_name, frame in frames:
        image_path = image_root / image_name
        if not image_path.is_file():
            raise FileNotFoundError(
                f"Missing paired undistorted RGB: {scene}/{image_name}"
            )
        output = output_root / f"{stem}.png"
        if valid_existing_depth(output):
            reused += 1
            retained += output.stat().st_size
            continue
        _, depth, _ = engine.renderAll(cameras[image_name], NEAR, FAR)
        depth = np.asarray(depth, dtype=np.float32)
        if row["mask_required"]:
            mask_name = Path(str(frame.get("mask_path", stem + ".png"))).name
            mask_path = mask_root / mask_name
            if not mask_path.is_file():
                raise FileNotFoundError(
                    f"Missing required official mask: {scene}/{mask_name}"
                )
            depth = apply_validity_mask(depth, mask_path)
        saved = save_depth_atomic(output, depth)
        count = int(np.count_nonzero(saved))
        if not count:
            output.unlink(missing_ok=True)
            excluded_frames.append(
                dict(stem=stem, image_name=image_name, reason="empty_rendered_depth")
            )
            continue
        valid_pixels += count
        retained += output.stat().st_size
        rendered += 1
    valid_frame_count = rendered + reused
    if valid_frame_count < MIN_VALID_FRAMES:
        raise ValueError(
            f"Only {valid_frame_count} valid rendered frames remain for {scene}; at least {MIN_VALID_FRAMES} are required"
        )
    marker = data_root / "rendered_depth_markers" / f"{scene}.json"
    write_json(
        marker,
        dict(
            schema="scannetpp_training_depth_scene_v1",
            scene=scene,
            frame_count=len(frames),
            valid_frame_count=valid_frame_count,
            excluded_frames=excluded_frames,
            rendered=rendered,
            reused=reused,
            valid_pixels_new=valid_pixels,
            retained_bytes=retained,
            width=WIDTH,
            height=HEIGHT,
            unit="millimetres",
            quantity="camera_z",
            near=NEAR,
            far=FAR,
            mask_required=bool(row["mask_required"]),
            finished_utc=datetime.now(timezone.utc).isoformat(),
        ),
    )
    return marker
