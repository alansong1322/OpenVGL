"""MVImgNet (https://github.com/GAP-LAB-CUHK-SZ/MVImgNet).

    <data_root>/<category>/<sequence>/images/*.jpg
"""
import os

from .base import SequenceDataset, list_dirs, list_images


class MVImgNetDataset(SequenceDataset):
    name = "mvimgnet"

    def __init__(self, strides=(2, 3, 4), min_frames=24, **kwargs):
        super().__init__(strides=strides, min_frames=min_frames, **kwargs)

    def list_sequences(self):
        return [os.path.join(category, sequence) for category in list_dirs(self.data_root)
                for sequence in list_dirs(os.path.join(self.data_root, category))]

    def list_frames(self, sequence):
        return list_images(os.path.join(self.data_root, sequence, "images"))
