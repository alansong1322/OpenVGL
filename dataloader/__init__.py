"""Data loading shared by the tasks: multi-view collation, dynamic batches, evaluation loaders."""
import math

import numpy as np
import torch
from hydra.utils import instantiate
from torch.utils.data import DataLoader, Dataset
from torch.utils.data._utils.collate import default_collate

from .batched_sampler import DynamicBatchSampler, DynamicDistributedSampler, PairBatchSampler


def collate_views(batch):
    """List (batch) of lists (views) of dicts -> list (views) of batched dicts."""
    if isinstance(batch[0], dict):
        batch = [batch]
    num_views = len(batch[0])
    keys = batch[0][0].keys()
    out = [{k: [] for k in keys} for _ in range(num_views)]
    for sample in batch:
        for i in range(num_views):
            for k in keys:
                out[i][k].append(sample[i].get(k, None))
    for i in range(num_views):
        for k, data in out[i].items():
            try:
                out[i][k] = default_collate(data)
            except Exception:
                out[i][k] = data
    return out


class ResizedDataset(Dataset):
    """Virtually resize a dataset to `new_size` items: each epoch is a fresh permutation of the
    underlying items, repeated as often as needed (set_epoch must be called every epoch)."""

    def __init__(self, new_size, dataset):
        self.new_size = int(new_size)
        self.dataset = dataset

    def __len__(self):
        return self.new_size

    def set_epoch(self, epoch, base_seed=777):
        rng = np.random.default_rng(seed=epoch + base_seed)
        perm = rng.permutation(len(self.dataset))
        self._idxs_mapping = np.concatenate([perm] * (1 + (len(self) - 1) // len(self.dataset)))[:self.new_size]

    def __getitem__(self, idx):
        idx, *rest = idx if isinstance(idx, tuple) else (idx,)
        return self.dataset[(int(self._idxs_mapping[idx]), *rest)]


def all_resolutions(aspect_ratio_range, pixel_count_range, patch_size):
    """Every (width, height), both multiples of `patch_size`, with width / height in `aspect_ratio_range`
    and width * height in `pixel_count_range`."""
    min_ar, max_ar = aspect_ratio_range
    min_px, max_px = pixel_count_range
    out = set()
    for w in range(int(math.sqrt(min_px * min_ar)) // patch_size * patch_size,
                   int(math.sqrt(max_px * max_ar)) // patch_size * patch_size + patch_size + 1, patch_size):
        if w == 0:
            continue
        h_lo = math.ceil(max(w / max_ar, min_px / w) / patch_size) * patch_size
        h_hi = math.floor(min(w / min_ar, max_px / w) / patch_size) * patch_size
        for h in range(h_lo, h_hi + 1, patch_size):
            if h and min_px <= w * h <= max_px and min_ar <= w / h <= max_ar:
                out.add((w, h))
    return sorted(out)


def train_resolutions(cfg):
    """`train.resolution` if given, else all resolutions allowed by `train.aspect_ratio_range` /
    `train.pixel_count_range` (one is drawn per batch)."""
    if cfg.train.get("resolution"):
        return cfg.train.resolution
    return all_resolutions(cfg.train.aspect_ratio_range, cfg.train.pixel_count_range, cfg.train.patch_size)


def build_train_dataloader(cfg, rank, world_size):
    """Training loader: every batch has a random number of views in `train.image_num_range` and
    floor(max_img_per_gpu / num_views) samples; samples are sharded over ranks by the sampler."""
    resolutions = train_resolutions(cfg)
    dataset = instantiate(cfg.train_dataset.dataset, resolution=resolutions, mode='train')
    dataset.convert_attributes()
    dataset = ResizedDataset(cfg.train_dataset.length, dataset)
    dataset.set_epoch(0, cfg.train.base_seed)

    image_num_range = cfg.train.image_num_range
    max_img_per_gpu = cfg.train.max_img_per_gpu
    needed = (max_img_per_gpu // image_num_range[0]) * cfg.train.iters_per_epoch
    assert needed < len(dataset) // world_size, f'train_dataset.length too small ({needed} samples per rank needed)'

    sampler = DynamicDistributedSampler(dataset, num_replicas=world_size, rank=rank, seed=cfg.train.base_seed,
                                        shuffle=True, drop_last=True)
    batch_sampler = DynamicBatchSampler(sampler, len(resolutions), image_num_range,
                                        seed=cfg.train.base_seed, max_img_per_gpu=max_img_per_gpu, rank=rank)
    return DataLoader(dataset, batch_sampler=batch_sampler, num_workers=cfg.train.num_workers, pin_memory=True,
                      persistent_workers=cfg.train.num_workers > 0, prefetch_factor=2 if cfg.train.num_workers else None,
                      collate_fn=collate_views)


class SeededSequenceView(Dataset):
    """Evaluation view of a dataset over `indices`, one sequence per item. The dataset rng is reseeded
    per index, and a sample that fails to load returns None instead of a substitute sequence."""

    def __init__(self, dataset, indices, seed=2024):
        self.dataset = dataset
        self.indices = [int(i) for i in indices]
        self.seed = seed

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        self.dataset._rng = np.random.default_rng(self.seed + idx)
        views = self.dataset[idx]
        return views if views[0]['idx'][0] == idx else None


def _collate_skip_failed(batch):
    batch = [b for b in batch if b is not None]
    return collate_views(batch) if batch else None


def build_eval_dataloader(dataset, indices=None, num_workers=4, seed=2024):
    """One sequence per batch (metrics are computed per sequence); failed sequences yield None."""
    indices = range(len(dataset)) if indices is None else indices
    return DataLoader(SeededSequenceView(dataset, indices, seed), batch_size=1, shuffle=False,
                      num_workers=num_workers, collate_fn=_collate_skip_failed)


def seed_worker_globals(worker_id):
    """Seed the global `numpy` / `random` state of a worker from the loader's generator, so that datasets
    drawing from them (StaticThings3D) yield the same samples on every run."""
    import random
    seed = (torch.initial_seed() + worker_id) % (1 << 31)
    np.random.seed(seed)
    random.seed(seed)


def build_pair_dataloader(dataset, batch_size, num_workers=8, world_size=1, rank=0, shuffle=True, seed=42,
                          persistent_workers=False, generator=None, worker_init_fn=None):
    """Loader of fixed-size batches of image pairs, one resolution per batch (`PairBatchSampler`).
    Call `loader.batch_sampler.set_epoch(e)` before iterating to get a new order. For reproducible
    samples pass a seeded `generator` and `worker_init_fn=seed_worker_globals`."""
    sampler = PairBatchSampler(len(dataset), batch_size, len(dataset._resolutions), world_size=world_size,
                               rank=rank, shuffle=shuffle, seed=seed)
    return DataLoader(dataset, batch_sampler=sampler, num_workers=num_workers, pin_memory=True,
                      collate_fn=collate_views, worker_init_fn=worker_init_fn if num_workers else None,
                      persistent_workers=persistent_workers and num_workers > 0, generator=generator,
                      prefetch_factor=2 if num_workers else None)
