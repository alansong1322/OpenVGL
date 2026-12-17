"""Ego4D (https://ego4d-data.org/), with the frames of every video extracted.

    <data_root>/<video uid>/frame_*.jpg
"""
import os

from .base import SequenceDataset, list_dirs, list_images


class Ego4DDataset(SequenceDataset):
    name = "ego4d"

    def __init__(self, strides=(6, 8, 10), min_frames=24, **kwargs):
        super().__init__(strides=strides, min_frames=min_frames, **kwargs)

    def list_sequences(self):
        return list_dirs(self.data_root)

    def list_frames(self, sequence):
        return list_images(os.path.join(self.data_root, sequence), prefix="frame_")
