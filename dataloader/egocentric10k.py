"""Egocentric-10K (https://huggingface.co/datasets/builddotai/Egocentric-10K), with the frames of every clip
extracted.

    <data_root>/factory_<###>/workers/worker_<###>/<clip>/frame_*.jpg
    e.g. factory_001/workers/worker_001/factory001_worker001_00001/frame_000001.jpg
"""
import os

from .base import SequenceDataset, list_dirs, list_images


class Egocentric10KDataset(SequenceDataset):
    name = "egocentric10k"

    def __init__(self, strides=(6, 8, 10), min_frames=24, **kwargs):
        super().__init__(strides=strides, min_frames=min_frames, **kwargs)

    def list_sequences(self):
        sequences = []
        for factory in list_dirs(self.data_root):
            workers = os.path.join(self.data_root, factory, "workers")
            if not os.path.isdir(workers):
                continue
            for worker in list_dirs(workers):
                sequences += [os.path.join(factory, "workers", worker, clip)
                              for clip in list_dirs(os.path.join(workers, worker))]
        return sequences

    def list_frames(self, sequence):
        return list_images(os.path.join(self.data_root, sequence), prefix="frame_")
