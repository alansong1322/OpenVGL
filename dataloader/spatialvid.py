"""SpatialVID (https://github.com/NJU-3DV/SpatialVID), with the frames of every clip extracted.

    <data_root>/<clip id>/img/frame_*.jpg

`sequence_list` is a text file with the clip ids to use, one per line
(data_preparation/spatialvid_sequences_hq.txt: the clips used for pre-training).
"""
import os

from .base import SequenceDataset, list_dirs, list_images


class SpatialVIDDataset(SequenceDataset):
    name = "spatialvid"

    def __init__(self, strides=(2, 3, 4), min_frames=24, sequence_list=None, **kwargs):
        self.sequence_list = sequence_list    # text file with one clip id per line; None: every folder of data_root
        super().__init__(strides=strides, min_frames=min_frames, **kwargs)

    def list_sequences(self):
        if self.sequence_list is None:
            return list_dirs(self.data_root)
        with open(self.sequence_list) as f:
            return [line.strip() for line in f if line.strip()]

    def list_frames(self, sequence):
        return list_images(os.path.join(self.data_root, sequence, "img"), prefix="frame_")
