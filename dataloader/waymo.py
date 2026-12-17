"""Waymo Open Dataset (https://waymo.com/open/), with the camera images extracted.

    <data_root>/images/<segment>/<frame>_<camera>.jpg

Every (segment, camera) pair is one sequence.
"""
import os

from .base import SequenceDataset, list_dirs


class WaymoDataset(SequenceDataset):
    name = "waymo"

    def __init__(self, strides=(1, 2, 3), min_frames=24, cameras=None, **kwargs):
        self.cameras = None if cameras is None else {str(c) for c in cameras}    # None: all cameras
        super().__init__(strides=strides, min_frames=min_frames, **kwargs)

    def _segment_frames(self, segment):
        """{camera: [(frame, file name)]} of a segment."""
        per_camera = {}
        for f in os.listdir(os.path.join(self.data_root, "images", segment)):
            if f.endswith(".jpg"):
                frame, camera = f[:-len(".jpg")].split("_")
                per_camera.setdefault(camera, []).append((int(frame), f))
        return per_camera

    def list_sequences(self):
        return [os.path.join(segment, camera) for segment in list_dirs(os.path.join(self.data_root, "images"))
                for camera in sorted(self._segment_frames(segment))
                if self.cameras is None or camera in self.cameras]

    def list_frames(self, sequence):
        segment, camera = sequence.split("/")
        return [os.path.join(self.data_root, "images", segment, f)
                for _, f in sorted(self._segment_frames(segment).get(camera, []))]
