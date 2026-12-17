"""EPIC-KITCHENS (https://epic-kitchens.github.io/), with the RGB frames extracted.

    <data_root>/<participant>/<video>/frame_*.jpg
"""
import os

from .base import SequenceDataset, list_dirs, list_images


class EpicKitchensDataset(SequenceDataset):
    name = "epickitchens"

    def __init__(self, strides=(15, 16, 17, 18, 19, 20), min_frames=24, **kwargs):
        super().__init__(strides=strides, min_frames=min_frames, **kwargs)

    def list_sequences(self):
        return [os.path.join(participant, video) for participant in list_dirs(self.data_root)
                for video in list_dirs(os.path.join(self.data_root, participant))]

    def list_frames(self, sequence):
        return list_images(os.path.join(self.data_root, sequence), prefix="frame_")
