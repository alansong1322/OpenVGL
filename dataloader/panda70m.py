"""Panda-70M (https://github.com/snap-research/Panda-70M), with the frames of every clip extracted.

    <data_root>/<shard>/<clip>/frame_*.jpg        e.g. 00000/0000000_00000/frame_000001.jpg

`sequence_list` is an optional text file with the clips to use, one `<shard>/<clip>` per line.
"""
import os

from .base import SequenceDataset, list_dirs, list_images


class Panda70MDataset(SequenceDataset):
    name = "panda70m"

    def __init__(self, strides=(2, 3, 4), min_frames=24, sequence_list=None, **kwargs):
        self.sequence_list = sequence_list    # None: every clip folder of data_root
        super().__init__(strides=strides, min_frames=min_frames, **kwargs)

    def list_sequences(self):
        if self.sequence_list is not None:
            with open(self.sequence_list) as f:
                return [line.strip() for line in f if line.strip()]
        return [os.path.join(shard, clip) for shard in list_dirs(self.data_root)
                for clip in list_dirs(os.path.join(self.data_root, shard))]

    def list_frames(self, sequence):
        return list_images(os.path.join(self.data_root, sequence), prefix="frame_")
