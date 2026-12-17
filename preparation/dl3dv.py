import json
from pathlib import Path
import struct
import numpy as np

PARAM_COUNTS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8}
OBS_DTYPE = np.dtype([("xy", "<f8", (2,)), ("pid", "<i8")])
POLICY = dict(
    min_track_length=3,
    max_point_mean_reprojection_error=2.0,
    max_observation_reprojection_error=3.0,
    min_points_per_frame=32,
    min_usable_frames=16,
    max_pose_rotation_error_deg=0.05,
    max_pose_center_relative_error=0.001,
)


def unpack(f, layout):
    layout = struct.Struct("<" + layout)
    data = f.read(layout.size)
    if len(data) != layout.size:
        raise ValueError("Truncated COLMAP binary")
    return layout.unpack(data)


def quat_rotation(q):
    if not np.isfinite(q).all() or not np.isclose(np.linalg.norm(q), 1.0, atol=1e-05):
        raise ValueError("Invalid camera quaternion")
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
            [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
            [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
        ]
    )


def read_model(root):
    cameras = {}
    images = {}
    points = {}
    with (root / "cameras.bin").open("rb") as f:
        (count,) = unpack(f, "Q")
        if not 0 < count < 100000:
            raise ValueError("Invalid camera count")
        for _ in range(count):
            cid, model, w, h = unpack(f, "iiQQ")
            if model not in PARAM_COUNTS:
                raise ValueError("Unsupported COLMAP camera model " + str(model))
            params = np.array(unpack(f, "d" * PARAM_COUNTS[model]))
            if cid in cameras or not np.isfinite(params).all() or min(w, h) <= 0:
                raise ValueError("Invalid/duplicate camera")
            if model in (0, 2, 3):
                fx, fy, cx, cy = (params[0], params[0], params[1], params[2])
            else:
                fx, fy, cx, cy = params[:4]
            if min(fx, fy) <= 0:
                raise ValueError("Nonpositive focal length")
            d = np.zeros(4)
            if model == 2:
                d[0] = params[3]
            if model == 3:
                d[:2] = params[3:5]
            if model == 4:
                d[:] = params[4:8]
            cameras[cid] = dict(
                size=(w, h),
                model=model,
                K=np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]),
                d=d,
            )
        if f.read(1):
            raise ValueError("Trailing camera bytes")
    with (root / "images.bin").open("rb") as f:
        (count,) = unpack(f, "Q")
        if not 0 < count < 100000:
            raise ValueError("Invalid image count")
        for _ in range(count):
            values = unpack(f, "idddddddi")
            iid, cid = (values[0], values[-1])
            rotation = quat_rotation(np.array(values[1:5]))
            translation = np.array(values[5:8])
            name = bytearray()
            while True:
                c = f.read(1)
                if not c or len(name) > 4096:
                    raise ValueError("Invalid image name")
                if c == b"\x00":
                    break
                name.extend(c)
            name = name.decode("utf-8")
            if (
                iid in images
                or cid not in cameras
                or (not np.isfinite(translation).all())
            ):
                raise ValueError("Invalid image pose")
            (n,) = unpack(f, "Q")
            if n > 5000000:
                raise ValueError("Invalid observation count")
            raw = f.read(n * 24)
            if len(raw) != n * 24:
                raise ValueError("Truncated observations")
            obs = np.frombuffer(raw, dtype=OBS_DTYPE)
            if not np.isfinite(obs["xy"]).all():
                raise ValueError("Invalid pixel observations")
            images[iid] = dict(
                name=name,
                cid=cid,
                R=rotation,
                t=translation,
                C=-rotation.T @ translation,
                obs=obs,
            )
        if f.read(1):
            raise ValueError("Trailing image bytes")
    with (root / "points3D.bin").open("rb") as f:
        (count,) = unpack(f, "Q")
        if not 0 < count < 5000000:
            raise ValueError("Invalid sparse point count")
        for _ in range(count):
            values = unpack(f, "QdddBBBdQ")
            pid = values[0]
            xyz = np.array(values[1:4])
            error = values[7]
            n = values[8]
            if (
                pid in points
                or not np.isfinite(xyz).all()
                or (not np.isfinite(error))
                or (error < 0)
                or (n > len(images))
            ):
                raise ValueError("Invalid sparse point")
            raw = f.read(n * 8)
            if len(raw) != n * 8:
                raise ValueError("Truncated point track")
            track = np.frombuffer(raw, dtype="<i4").reshape(-1, 2)
            for iid, idx in track:
                if (
                    iid not in images
                    or not 0 <= idx < len(images[iid]["obs"])
                    or images[iid]["obs"]["pid"][idx] != pid
                ):
                    raise ValueError("Inconsistent reciprocal point track")
            points[pid] = (xyz, error, n)
        if f.read(1):
            raise ValueError("Trailing point bytes")
    return (cameras, images, points)


def fit_world_mapping(col_rotations, col_centers, gt_rotations, gt_centers):
    relative = gt_rotations @ col_rotations.transpose(0, 2, 1)
    u, _, vt = np.linalg.svd(relative.sum(axis=0))
    rot = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    source = col_centers @ rot.T
    a = source - source.mean(0)
    b = gt_centers - gt_centers.mean(0)
    denom = np.sum(a * a)
    if denom < 1e-10:
        raise ValueError("Camera path too degenerate to validate label scale")
    scale = float(np.sum(a * b) / denom)
    offset = gt_centers.mean(0) - scale * source.mean(0)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid COLMAP-to-camera scale")
    radius = np.sqrt(np.mean(np.sum(b * b, axis=1)))
    center_errors = np.linalg.norm(scale * source + offset - gt_centers, axis=1) / max(
        radius, 1e-12
    )
    delta = (rot @ col_rotations).transpose(0, 2, 1) @ gt_rotations
    angles = np.degrees(
        np.arccos(np.clip((np.trace(delta, axis1=1, axis2=2) - 1) / 2, -1, 1))
    )
    if (
        center_errors.max() > POLICY["max_pose_center_relative_error"]
        or angles.max() > POLICY["max_pose_rotation_error_deg"]
    ):
        raise ValueError("Sparse reconstruction does not match processed camera poses")
    return dict(
        scale=scale,
        rotation=rot.tolist(),
        translation=offset.tolist(),
        max_center_relative_error=float(center_errors.max()),
        max_rotation_error_deg=float(angles.max()),
    )


def validate(root, row, receipt):
    import h5py
    import cv2
    from PIL import Image

    cameras, images, points = read_model(root)
    metadata = json.loads(Path(row["camera_json"]).read_text())
    rgb = {p.name: p for p in Path(row["rgb_root"]).iterdir() if p.is_file()}
    by_stem = {Path(v["name"]).stem: v for v in images.values()}
    if len(by_stem) != len(images):
        raise ValueError("Ambiguous COLMAP frame names")
    matched = []
    unmatched = []
    for frame in metadata["frames"]:
        name = Path(frame["file_path"]).name
        if name not in rgb:
            continue
        stem = Path(name).stem
        if stem not in by_stem:
            unmatched.append(name)
            continue
        image = by_stem[stem]
        c2w = np.asarray(frame["transform_matrix"], dtype=np.float64) @ np.diag(
            [1, -1, -1, 1.0]
        )
        if not np.isfinite(c2w).all() or not np.allclose(
            c2w[:3, :3].T @ c2w[:3, :3], np.eye(3), atol=1e-05
        ):
            raise ValueError("Invalid processed camera pose")
        matched.append((frame, rgb[name], image, c2w))
    if len(matched) < POLICY["min_usable_frames"]:
        raise ValueError("Insufficient matching RGB/camera frames")
    mapping = fit_world_mapping(
        np.array([x[2]["R"].T for x in matched]),
        np.array([x[2]["C"] for x in matched]),
        np.array([x[3][:3, :3] for x in matched]),
        np.array([x[3][:3, 3] for x in matched]),
    )
    final = root / "sparse_depth.h5"
    temporary = root / "sparse_depth.h5.partial"
    if final.exists():
        raise ValueError(
            "Refuse to overwrite existing sparse depth file without receipt"
        )
    frame_rows = []
    eligible = []
    with h5py.File(temporary, "w") as h:
        h.attrs["schema"] = "dl3dv_verified_sparse_depth_v1"
        h.attrs["camera_units"] = (
            "existing transforms.json units before training normalization"
        )
        h.attrs["xy_convention"] = (
            "COLMAP continuous corner-origin coordinates scaled to RGB; zero-index pixel sampling uses xy_rgb - 0.5"
        )
        h.attrs["colmap_to_camera_scale"] = mapping["scale"]
        h.attrs["policy_json"] = json.dumps(POLICY)
        group = h.create_group("frames")
        for frame, path, image, c2w in matched:
            cam = cameras[image["cid"]]
            w, hc = cam["size"]
            val = lambda key, default=None: frame.get(key, metadata.get(key, default))
            mw, mh = (float(val("w")), float(val("h")))
            expected = np.array(
                [val("fl_x"), val("fl_y"), val("cx"), val("cy")], dtype=float
            ) / [mw, mh, mw, mh]
            actual = np.array(
                [cam["K"][0, 0], cam["K"][1, 1], cam["K"][0, 2], cam["K"][1, 2]]
            ) / [w, hc, w, hc]
            if not np.allclose(expected, actual, rtol=1e-05, atol=1e-06):
                raise ValueError("Image intrinsics do not match COLMAP")
            if not np.allclose(
                [val(k, 0.0) for k in ("k1", "k2", "p1", "p2")], cam["d"], atol=1e-06
            ):
                raise ValueError("Image distortion does not match COLMAP")
            with Image.open(path) as im:
                size = np.array(im.size)
            ids = image["obs"]["pid"]
            valid = np.array(
                [
                    pid in points
                    and points[pid][2] >= POLICY["min_track_length"]
                    and (points[pid][1] <= POLICY["max_point_mean_reprojection_error"])
                    for pid in ids
                ]
            )
            ids = ids[valid]
            uv = image["obs"]["xy"][valid]
            if len(ids):
                xyz = np.array([points[pid][0] for pid in ids])
                local = xyz @ image["R"].T + image["t"]
                projected, _ = cv2.projectPoints(
                    local, np.zeros(3), np.zeros(3), cam["K"], cam["d"]
                )
                error = np.linalg.norm(projected[:, 0] - uv, axis=1)
                uv_rgb = uv * size / np.array([w, hc])
                valid = (
                    (local[:, 2] > 0)
                    & np.isfinite(local).all(axis=1)
                    & (error <= POLICY["max_observation_reprojection_error"])
                )
                valid &= (
                    (uv_rgb[:, 0] >= 0.5)
                    & (uv_rgb[:, 0] <= size[0] - 0.5)
                    & (uv_rgb[:, 1] >= 0.5)
                    & (uv_rgb[:, 1] <= size[1] - 0.5)
                )
                ids, uv_rgb, local, error = (
                    ids[valid],
                    uv_rgb[valid],
                    local[valid] * mapping["scale"],
                    error[valid],
                )
            else:
                uv_rgb = np.empty((0, 2))
                local = np.empty((0, 3))
                error = np.empty(0)
            usable = len(ids) >= POLICY["min_points_per_frame"]
            entry = dict(
                name=path.name,
                points=len(ids),
                usable=usable,
                source_size=[int(w), int(hc)],
                rgb_size=size.tolist(),
            )
            frame_rows.append(entry)
            if not usable:
                continue
            eligible.append(path.name)
            g = group.create_group(path.stem)
            g.attrs["rgb_name"] = path.name
            g.attrs["rgb_size"] = size
            for key, array in dict(
                xy_rgb=uv_rgb.astype("float32"),
                depth_z=local[:, 2].astype("float32"),
                local_xyz=local.astype("float32"),
                point_ids=ids,
                reprojection_error=error.astype("float32"),
            ).items():
                g.create_dataset(
                    key,
                    data=array,
                    compression="gzip",
                    compression_opts=1,
                    shuffle=True,
                    fletcher32=True,
                )
        h.flush()
    accepted = len(eligible) >= POLICY["min_usable_frames"]
    temporary.replace(final)
    result = dict(
        scene=row["scene"],
        eligible=accepted,
        policy=POLICY,
        mapping=mapping,
        sparse_points=len(points),
        source_registered_frames=len(images),
        matched_frames=len(matched),
        usable_frame_count=len(eligible),
        usable_rgb_names=eligible,
        unmatched_rgb_names=unmatched,
        frames=frame_rows,
        sparse_depth_file=str(final),
        camera_json=row["camera_json"],
        source_files=receipt["files"],
        training_changed=False,
    )
    return result
