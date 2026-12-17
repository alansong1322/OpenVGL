"""EgoDex (https://github.com/apple/ml-egodex), with the frames of every episode extracted.

    <data_root>/<part>/<task>/<episode>/frame_*.jpg        e.g. part1/<task>/0/frame_000001.jpg
"""
import os

from .base import SequenceDataset, list_dirs, list_images


class EgoDexDataset(SequenceDataset):
    name = "egodex"

    def __init__(self, strides=(6, 8, 10), min_frames=24, parts=None, **kwargs):
        self.parts = parts    # e.g. [part1, part2]; None: every folder of data_root
        super().__init__(strides=strides, min_frames=min_frames, **kwargs)

    def list_sequences(self):
        return [os.path.join(part, task, episode)
                for part in (self.parts or list_dirs(self.data_root))
                for task in list_dirs(os.path.join(self.data_root, part))
                for episode in list_dirs(os.path.join(self.data_root, part, task))]

    def list_frames(self, sequence):
        return list_images(os.path.join(self.data_root, sequence), prefix="frame_")
