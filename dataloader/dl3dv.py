"""DL3DV-10K (https://github.com/DL3DV-10K/Dataset), 960P release.

    <data_root>/<subset>/<sequence>/images_4/frame_*.png        subset: 1K, 2K, ..., 11K
"""
import os

from .base import SequenceDataset, list_dirs, list_images


class DL3DVDataset(SequenceDataset):
    name = "dl3dv"

    def __init__(self, strides=(4, 5, 6, 7, 8, 9, 10), min_frames=8, subsets=None, **kwargs):
        self.subsets = subsets    # e.g. ["1K", "3K"]; None: every sub-folder of data_root
        super().__init__(strides=strides, min_frames=min_frames, **kwargs)

    def list_sequences(self):
        subsets = list_dirs(self.data_root) if self.subsets is None else list(self.subsets)
        return [os.path.join(subset, sequence) for subset in subsets
                for sequence in list_dirs(os.path.join(self.data_root, subset))]

    def list_frames(self, sequence):
        return list_images(os.path.join(self.data_root, sequence, "images_4"), prefix="frame_", suffix=".png")
