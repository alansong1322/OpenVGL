import random
import numpy as np
import torch
from torch.utils.data import Dataset


class SeededMixture(Dataset):

    def __init__(self, mixture):
        self.mixture = mixture

    def __len__(self):
        return len(self.mixture)

    def set_epoch(self, epoch, base_seed=None):
        self.mixture.set_epoch(epoch, base_seed)

    def __getitem__(self, key):
        child_index, index, res, frames, seed, mono = key
        child = self.mixture.datasets[child_index]
        base = child
        while hasattr(base, "dataset"):
            base = base.dataset
        base._rng = np.random.default_rng(seed)
        np_state, py_state = (np.random.get_state(), random.getstate())
        with torch.random.fork_rng(devices=[]):
            try:
                np.random.seed(seed)
                random.seed(seed)
                torch.manual_seed(seed)
                views = child[index, res, frames]
            finally:
                np.random.set_state(np_state)
                random.setstate(py_state)
        if len(views) != frames:
            raise ValueError(f"Expected {frames} views, got {len(views)}")
        for view in views:
            view["sampling_mono"] = bool(mono)
            view["sampling_source"] = self.mixture.names[child_index]
            view["sampling_seed"] = seed
        return views
