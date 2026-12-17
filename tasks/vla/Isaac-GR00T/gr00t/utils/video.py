# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import torch  # noqa: F401 # isort: skip
import torchvision  # noqa: F401 # isort: skip
import os
import sys
import time

import av
import cv2
import numpy as np

# Video reads off a shared network filesystem occasionally stall. OpenCV's ffmpeg backend
# gives up after its 30s interrupt timeout, and VideoCapture then reports an intact file as
# unopenable (or truncated -- "moov atom not found"), even though the same read succeeds a
# moment later. Unretried, one such stall raises inside a DataLoader worker and takes down a
# whole training run, so transient failures are retried before giving up.
VIDEO_READ_ATTEMPTS = int(os.environ.get("GR00T_VIDEO_READ_ATTEMPTS", "5"))
VIDEO_READ_RETRY_DELAY = float(os.environ.get("GR00T_VIDEO_READ_RETRY_DELAY", "2.0"))


def _opencv_read_frames(
    video_path: str,
    get_indices,
    video_backend_kwargs: dict,
) -> np.ndarray:
    """Read frames with OpenCV, retrying transient I/O failures.

    Args:
        video_path (str): Path to the video file.
        get_indices (Callable[[cv2.VideoCapture], Sequence[int]]): Returns the frame indices to
            read, given the opened capture (some callers derive them from the video's own fps).
        video_backend_kwargs (dict): Keyword arguments for cv2.VideoCapture.

    Returns:
        np.ndarray: Frames in RGB order. Shape: (T, H, W, C)
    """
    last_error: Exception | None = None
    for attempt in range(VIDEO_READ_ATTEMPTS):
        if attempt > 0:
            print(
                f"Retrying video read ({attempt}/{VIDEO_READ_ATTEMPTS - 1}) for {video_path} "
                f"after: {last_error}",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(VIDEO_READ_RETRY_DELAY * attempt)
        cap = cv2.VideoCapture(video_path, **video_backend_kwargs)
        try:
            if not cap.isOpened():
                last_error = ValueError(f"Unable to open video file: {video_path}")
                continue
            frames = []
            for idx in get_indices(cap):
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if not ret:
                    last_error = ValueError(
                        f"Unable to read frame at index {idx} from {video_path}"
                    )
                    frames = None
                    break
                frames.append(frame)
        except (cv2.error, ValueError) as e:  # a stalled read can surface as an error too
            last_error = e
            continue
        finally:
            cap.release()
        if frames is not None:
            return np.flip(np.array(frames), axis=-1)
    assert last_error is not None
    raise last_error


def get_frames_by_indices(
    video_path: str,
    indices: list[int] | np.ndarray,
    video_backend: str = "decord",
    video_backend_kwargs: dict = {},
) -> np.ndarray:
    if video_backend == "decord":
        import decord

        vr = decord.VideoReader(video_path, **video_backend_kwargs)
        frames = vr.get_batch(indices)
        return frames.asnumpy()
    elif video_backend == "opencv":
        return _opencv_read_frames(video_path, lambda cap: indices, video_backend_kwargs)
    else:
        raise NotImplementedError


def get_frames_by_timestamps(
    video_path: str,
    timestamps: list[float] | np.ndarray,
    video_backend: str = "decord",
    video_backend_kwargs: dict = {},
) -> np.ndarray:
    """Get frames from a video at specified timestamps.
    Args:
        video_path (str): Path to the video file.
        timestamps (list[int] | np.ndarray): Timestamps to retrieve frames for, in seconds.
        video_backend (str, optional): Video backend to use. Defaults to "decord".
    Returns:
        np.ndarray: Frames at the specified timestamps.
    """
    if video_backend == "decord":
        import decord

        vr = decord.VideoReader(video_path, **video_backend_kwargs)
        num_frames = len(vr)
        # Retrieve the timestamps for each frame in the video
        frame_ts: np.ndarray = vr.get_frame_timestamp(range(num_frames))
        # Map each requested timestamp to the closest frame index
        # Only take the first element of the frame_ts array which corresponds to start_seconds
        indices = np.abs(frame_ts[:, :1] - timestamps).argmin(axis=0)
        frames = vr.get_batch(indices)
        return frames.asnumpy()
    elif video_backend == "opencv":

        def indices_from_capture(cap):
            # Retrieve the total number of frames
            num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            # Calculate timestamps for each frame
            fps = cap.get(cv2.CAP_PROP_FPS)
            if num_frames <= 0 or fps <= 0:
                # A half-open capture reports no frames; treat it as a transient failure
                raise ValueError(
                    f"Unable to read video metadata ({num_frames=}, {fps=}): {video_path}"
                )
            frame_ts = np.arange(num_frames) / fps
            frame_ts = frame_ts[:, np.newaxis]  # Reshape to (num_frames, 1) for broadcasting
            # Map each requested timestamp to the closest frame index
            return np.abs(frame_ts - timestamps).argmin(axis=0)

        return _opencv_read_frames(video_path, indices_from_capture, video_backend_kwargs)
    elif video_backend == "torchvision_av":
        # set backend
        torchvision.set_video_backend("pyav")
        # set a video stream reader
        reader = torchvision.io.VideoReader(video_path, "video")
        # set the first and last requested timestamps
        # Note: previous timestamps are usually loaded, since we need to access the previous key frame
        first_ts = timestamps[0]
        last_ts = timestamps[-1]
        # access closest key frame of the first requested frame
        # Note: closest key frame timestamp is usally smaller than `first_ts` (e.g. key frame can be the first frame of the video)
        # for details on what `seek` is doing see: https://pyav.basswood-io.com/docs/stable/api/container.html?highlight=inputcontainer#av.container.InputContainer.seek
        reader.seek(first_ts, keyframes_only=True)
        # load all frames until last requested frame
        loaded_frames = []
        loaded_ts = []
        for frame in reader:
            current_ts = frame["pts"]
            loaded_frames.append(frame["data"].numpy())
            loaded_ts.append(current_ts)
            if current_ts >= last_ts:
                break
            if len(loaded_frames) >= len(timestamps):
                break
        reader.container.close()
        reader = None
        frames = np.array(loaded_frames)
        return frames.transpose(0, 2, 3, 1)
    else:
        raise NotImplementedError


def get_all_frames(
    video_path: str,
    video_backend: str = "decord",
    video_backend_kwargs: dict = {},
    resize_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Get all frames from a video.
    Args:
        video_path (str): Path to the video file.
        video_backend (str, optional): Video backend to use. Defaults to "decord".
        video_backend_kwargs (dict, optional): Keyword arguments for the video backend.
        resize_size (tuple[int, int], optional): Resize size for the frames. Defaults to None.
    """
    if video_backend == "decord":
        import decord

        vr = decord.VideoReader(video_path, **video_backend_kwargs)
        frames = vr.get_batch(range(len(vr))).asnumpy()
    elif video_backend == "pyav":
        container = av.open(video_path)
        frames = []
        for frame in container.decode(video=0):
            frame = frame.to_ndarray(format="rgb24")
            frames.append(frame)
        frames = np.array(frames)
    elif video_backend == "torchvision_av":
        # set backend and reader
        torchvision.set_video_backend("pyav")
        reader = torchvision.io.VideoReader(video_path, "video")
        frames = []
        for frame in reader:
            frames.append(frame["data"].numpy())
        frames = np.array(frames)
        frames = frames.transpose(0, 2, 3, 1)
    else:
        raise NotImplementedError(f"Video backend {video_backend} not implemented")
    # resize frames if specified
    if resize_size is not None:
        frames = [cv2.resize(frame, resize_size) for frame in frames]
        frames = np.array(frames)
    return frames
