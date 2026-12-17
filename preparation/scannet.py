from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
import struct
import tempfile
import zlib
import numpy as np
from PIL import Image

HEADER_RANGE_BYTES = 4096
IMU_FRAME_FORMAT = "<15dQ"
IMU_FRAME_BYTES = struct.calcsize(IMU_FRAME_FORMAT)


@dataclass(frozen=True)
class SensorHeader:
    version: int
    sensor_name: str
    intrinsic_color: tuple[float, ...]
    extrinsic_color: tuple[float, ...]
    intrinsic_depth: tuple[float, ...]
    extrinsic_depth: tuple[float, ...]
    color_compression: int
    depth_compression: int
    color_width: int
    color_height: int
    depth_width: int
    depth_height: int
    depth_shift: float
    frame_count: int


@dataclass(frozen=True)
class SensorFrame:
    source_index: int
    camera_to_world: tuple[float, ...]
    timestamp_color: int
    timestamp_depth: int
    color_offset: int
    color_bytes: int
    depth_offset: int
    depth_bytes: int


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def parse_sensor_header(data: bytes) -> SensorHeader:
    offset = 0

    def take(fmt: str):
        nonlocal offset
        size = struct.calcsize(fmt)
        if offset + size > len(data):
            raise ValueError("Truncated ScanNet sensor header")
        value = struct.unpack_from(fmt, data, offset)
        offset += size
        return value[0] if len(value) == 1 else value

    version = int(take("<I"))
    if version != 4:
        raise ValueError(f"Unsupported ScanNet sensor version: {version}")
    name_length = int(take("<Q"))
    if name_length <= 0 or name_length > 1024 or offset + name_length > len(data):
        raise ValueError(f"Invalid ScanNet sensor-name length: {name_length}")
    sensor_name = data[offset : offset + name_length].decode("utf-8")
    offset += name_length
    intrinsic_color = tuple((float(value) for value in take("<16f")))
    extrinsic_color = tuple((float(value) for value in take("<16f")))
    intrinsic_depth = tuple((float(value) for value in take("<16f")))
    extrinsic_depth = tuple((float(value) for value in take("<16f")))
    color_compression = int(take("<i"))
    depth_compression = int(take("<i"))
    color_width = int(take("<I"))
    color_height = int(take("<I"))
    depth_width = int(take("<I"))
    depth_height = int(take("<I"))
    depth_shift = float(take("<f"))
    frame_count = int(take("<Q"))
    if min(color_width, color_height, depth_width, depth_height, frame_count) <= 0:
        raise ValueError("Non-positive ScanNet sensor dimensions/frame count")
    if not depth_shift > 0:
        raise ValueError("Non-positive ScanNet depth shift")
    return SensorHeader(
        version=version,
        sensor_name=sensor_name,
        intrinsic_color=intrinsic_color,
        extrinsic_color=extrinsic_color,
        intrinsic_depth=intrinsic_depth,
        extrinsic_depth=extrinsic_depth,
        color_compression=color_compression,
        depth_compression=depth_compression,
        color_width=color_width,
        color_height=color_height,
        depth_width=depth_width,
        depth_height=depth_height,
        depth_shift=depth_shift,
        frame_count=frame_count,
    )


def sensor_header_bytes(data: bytes) -> int:
    if len(data) < 12:
        raise ValueError("Truncated ScanNet sensor header")
    name_length = struct.unpack_from("<Q", data, 4)[0]
    result = 4 + 8 + int(name_length) + 4 * 16 * 4 + 2 * 4 + 4 * 4 + 4 + 8
    if result > len(data):
        raise ValueError("Truncated ScanNet sensor header")
    return result


def rigid_pose(matrix: np.ndarray) -> bool:
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        return False
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=0.002):
        return False
    rotation = matrix[:3, :3].astype(np.float64)
    return bool(
        np.max(np.abs(rotation.T @ rotation - np.eye(3))) <= 0.002
        and np.isclose(np.linalg.det(rotation), 1.0, atol=0.002)
    )


def sensor_frames(path: Path) -> tuple[SensorHeader, list[SensorFrame], int]:
    file_bytes = path.stat().st_size
    with path.open("rb") as handle:
        prefix = handle.read(HEADER_RANGE_BYTES)
        header = parse_sensor_header(prefix)
        handle.seek(sensor_header_bytes(prefix))
        frames = []
        for source_index in range(header.frame_count):
            fixed = handle.read(16 * 4 + 4 * 8)
            if len(fixed) != 96:
                raise ValueError(
                    f"Truncated ScanNet frame header {source_index}/{header.frame_count}"
                )
            pose = struct.unpack_from("<16f", fixed, 0)
            timestamp_color, timestamp_depth, color_bytes, depth_bytes = (
                struct.unpack_from("<QQQQ", fixed, 64)
            )
            color_offset = handle.tell()
            depth_offset = color_offset + int(color_bytes)
            next_offset = depth_offset + int(depth_bytes)
            if min(color_bytes, depth_bytes) <= 0 or next_offset > file_bytes:
                raise ValueError(f"Invalid ScanNet frame payload {source_index}")
            frames.append(
                SensorFrame(
                    source_index=source_index,
                    camera_to_world=tuple((float(value) for value in pose)),
                    timestamp_color=int(timestamp_color),
                    timestamp_depth=int(timestamp_depth),
                    color_offset=color_offset,
                    color_bytes=int(color_bytes),
                    depth_offset=depth_offset,
                    depth_bytes=int(depth_bytes),
                )
            )
            handle.seek(next_offset)
        count_bytes = handle.read(8)
        if len(count_bytes) != 8:
            raise ValueError("Truncated ScanNet IMU frame count")
        imu_frame_count = int(struct.unpack("<Q", count_bytes)[0])
        remaining = file_bytes - handle.tell()
        expected = imu_frame_count * IMU_FRAME_BYTES
        if remaining != expected:
            raise ValueError(
                f"ScanNet IMU trailer length mismatch: count={imu_frame_count} expected={expected} remaining={remaining}"
            )
        for imu_index in range(imu_frame_count):
            payload = handle.read(IMU_FRAME_BYTES)
            if len(payload) != IMU_FRAME_BYTES:
                raise ValueError(
                    f"Truncated ScanNet IMU frame {imu_index}/{imu_frame_count}"
                )
            values = struct.unpack(IMU_FRAME_FORMAT, payload)
            if not np.isfinite(values[:-1]).all():
                raise ValueError(f"Non-finite ScanNet IMU frame {imu_index}")
        if handle.tell() != file_bytes:
            raise ValueError("ScanNet stream parser did not consume the full file")
    return (header, frames, imu_frame_count)


def evenly_spaced_valid_frames(
    frames: list[SensorFrame], count: int
) -> list[SensorFrame]:
    valid = [
        frame
        for frame in frames
        if rigid_pose(np.asarray(frame.camera_to_world).reshape(4, 4))
    ]
    if len(valid) < count:
        raise ValueError(f"Only {len(valid)} rigid camera poses; need {count}")
    positions = np.linspace(0, len(valid) - 1, count, dtype=np.int64)
    if len(set(positions.tolist())) != count:
        raise ValueError("Dense ScanNet selection repeated a frame")
    return [valid[int(position)] for position in positions]


def write_matrix(path: Path, values: tuple[float, ...]) -> None:
    matrix = np.asarray(values, dtype=np.float64).reshape(4, 4)
    np.savetxt(path, matrix, fmt="%.9g")


def extract_scene(
    stream: Path, staging: Path, expected_frames: int
) -> dict[str, object]:
    header, frames, imu_frame_count = sensor_frames(stream)
    if header.color_compression != 2 or header.depth_compression != 1:
        raise ValueError(
            f"Unsupported ScanNet compression: color={header.color_compression} depth={header.depth_compression}"
        )
    selected = evenly_spaced_valid_frames(frames, expected_frames)
    for directory in ("color", "depth", "pose"):
        (staging / directory).mkdir(parents=True, exist_ok=True)
    write_matrix(staging / "intrinsics_color.txt", header.intrinsic_color)
    write_matrix(staging / "intrinsics_depth.txt", header.intrinsic_depth)
    write_matrix(staging / "extrinsics_color.txt", header.extrinsic_color)
    write_matrix(staging / "extrinsics_depth.txt", header.extrinsic_depth)
    output_records = []
    with stream.open("rb") as handle:
        for output_index, frame in enumerate(selected):
            handle.seek(frame.color_offset)
            color = handle.read(frame.color_bytes)
            if len(color) != frame.color_bytes or not color.startswith(b"\xff\xd8"):
                raise ValueError(f"Invalid JPEG payload for frame {frame.source_index}")
            color_path = staging / "color" / f"{output_index:06d}.jpg"
            color_path.write_bytes(color)
            with Image.open(color_path) as image:
                if image.size != (header.color_width, header.color_height):
                    raise ValueError(
                        "ScanNet JPEG dimensions disagree with sensor header"
                    )
            handle.seek(frame.depth_offset)
            compressed = handle.read(frame.depth_bytes)
            raw = zlib.decompress(compressed)
            expected_bytes = header.depth_width * header.depth_height * 2
            if len(raw) != expected_bytes:
                raise ValueError(
                    f"Invalid depth payload for frame {frame.source_index}"
                )
            depth = np.frombuffer(raw, dtype="<u2").reshape(
                header.depth_height, header.depth_width
            )
            if not np.any(depth > 0):
                raise ValueError(f"Empty depth payload for frame {frame.source_index}")
            Image.fromarray(depth).save(
                staging / "depth" / f"{output_index:06d}.png", format="PNG"
            )
            pose = np.asarray(frame.camera_to_world).reshape(4, 4)
            np.savetxt(staging / "pose" / f"{output_index:06d}.txt", pose, fmt="%.9g")
            output_records.append(
                {
                    "output_index": output_index,
                    "source_index": frame.source_index,
                    "timestamp_color": frame.timestamp_color,
                    "timestamp_depth": frame.timestamp_depth,
                }
            )
    result = {
        "schema": "scannet_dense_scene_v1",
        "source_stream": stream.name,
        "source_bytes": stream.stat().st_size,
        "source_frame_count": header.frame_count,
        "imu_frame_count": imu_frame_count,
        "output_frame_count": len(output_records),
        "color_size": [header.color_width, header.color_height],
        "depth_size": [header.depth_width, header.depth_height],
        "depth_shift": header.depth_shift,
        "frames": output_records,
    }
    atomic_json(staging / "dense_scene.json", result)
    return result
