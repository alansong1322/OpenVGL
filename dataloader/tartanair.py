"""TartanAir V2 (https://tartanair.org/), RGB images of the pinhole cameras.

    <data_root>/<environment>/Data_<easy|hard>/<P###>/image_<camera>/*.png

Every (trajectory, camera) pair is one sequence.
"""
import os

from .base import SequenceDataset, list_dirs, list_images


class TartanAirDataset(SequenceDataset):
    name = "tartanair"

    def __init__(self, strides=(2, 3, 4), min_frames=24, cameras=("lcam_front",), **kwargs):
        self.cameras = None if cameras is None else {f"image_{c}" for c in cameras}    # None: every camera found
        super().__init__(strides=strides, min_frames=min_frames, **kwargs)

    def list_sequences(self):
        sequences = []
        for env in list_dirs(self.data_root):
            for difficulty in list_dirs(os.path.join(self.data_root, env)):
                if not difficulty.startswith("Data_"):
                    continue
                for trajectory in list_dirs(os.path.join(self.data_root, env, difficulty)):
                    for camera in list_dirs(os.path.join(self.data_root, env, difficulty, trajectory)):
                        if camera.startswith("image_") and (self.cameras is None or camera in self.cameras):
                            sequences.append(os.path.join(env, difficulty, trajectory, camera))
        return sequences

    def list_frames(self, sequence):
        return list_images(os.path.join(self.data_root, sequence), suffix=".png")
