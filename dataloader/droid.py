"""DROID (https://droid-dataset.github.io/), with every camera video extracted to one folder of frames.

    <data_root>/<sequence>/frame_%05d.jpg
"""
import os

from .base import SequenceDataset, list_dirs, list_images


class DroidDataset(SequenceDataset):
    name = "droid"

    def __init__(self, strides=(1, 2), min_frames=24, **kwargs):
        super().__init__(strides=strides, min_frames=min_frames, **kwargs)

    def list_sequences(self):
        return list_dirs(self.data_root)

    def list_frames(self, sequence):
        return list_images(os.path.join(self.data_root, sequence), prefix="frame_")
