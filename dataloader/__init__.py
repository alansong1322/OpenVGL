"""Data loading for flow pre-training: image-only multi-view datasets, mixed by weight."""
import math

import numpy as np
import torch
from hydra.utils import instantiate
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from torch.utils.data._utils.collate import default_collate

from .batched_sampler import DynamicBatchSampler, DynamicDistributedSampler


def find_resolutions(aspect_ratio_range, pixel_count_range, patch_size=14):
    """All (width, height) that are multiples of `patch_size`, with width / height and width * height
    in the given ranges."""
    (min_ar, max_ar), (min_pixels, max_pixels) = aspect_ratio_range, pixel_count_range
    resolutions = []
    max_width = math.ceil(math.sqrt(max_pixels * max_ar) / patch_size) * patch_size
    for width in range(patch_size, max_width + 1, patch_size):
        min_height = math.ceil(max(width / max_ar, min_pixels / width) / patch_size) * patch_size
        max_height = math.floor(min(width / min_ar, max_pixels / width) / patch_size) * patch_size
        resolutions += [[width, height] for height in range(min_height, max_height + 1, patch_size)]
    return resolutions


def collate_views(batch):
    """List (batch) of lists (views) of dicts -> list (views) of batched dicts."""
    num_views = len(batch[0])
    keys = batch[0][0].keys()
    return [{k: default_collate([sample[i][k] for sample in batch]) for k in keys} for i in range(num_views)]


class MixedDataset(Dataset):
    """Virtual dataset of `length` items over several datasets, each with a share of the items
    proportional to its weight. Each epoch draws a fresh permutation of the sequences of every dataset,
    repeated as often as needed (set_epoch must be called every epoch)."""

    def __init__(self, length, datasets, weights):
        self.datasets = list(datasets)
        self.sizes = [max(int(w / sum(weights) * length), 1) for w in weights]
        self._ends = np.cumsum(self.sizes)

    def __len__(self):
        return int(self._ends[-1])

    def set_epoch(self, epoch, base_seed=777):
        self._idxs_mappings = []
        for dataset, size in zip(self.datasets, self.sizes):
            perm = np.random.default_rng(seed=epoch + base_seed).permutation(len(dataset))
            self._idxs_mappings.append(np.concatenate([perm] * (1 + (size - 1) // len(dataset)))[:size])

    def reseed(self, seed):
        for k, dataset in enumerate(self.datasets):
            dataset._rng = np.random.default_rng([seed, k])

    def __getitem__(self, idx):
        idx, *rest = idx if isinstance(idx, tuple) else (idx,)
        k = int(np.searchsorted(self._ends, idx, side="right"))
        local = idx - (int(self._ends[k - 1]) if k else 0)
        return self.datasets[k][(int(self._idxs_mappings[k][local]), *rest)]


def build_datasets(cfg, **kwargs):
    """Instantiate every entry of `cfg.datasets` that has a data_root. Returns the datasets and their weights."""
    datasets, weights = [], []
    for name, node in cfg.datasets.items():
        if node.data_root is None or node.weight <= 0:
            print(f"[dataloader] {name} is not used (no data_root)" if node.data_root is None else
                  f"[dataloader] {name} is not used (weight 0)")
            continue
        datasets.append(instantiate({k: v for k, v in node.items() if k != "weight"}, **kwargs))
        weights.append(float(node.weight))
    assert datasets, "no dataset: set data_root (or data_roots.<name> with --config-name multi)"
    return datasets, weights


def _seed_worker(worker_id):
    """Give every dataloader worker its own frame-sampling random stream."""
    info = torch.utils.data.get_worker_info()
    info.dataset.reseed(info.seed)


def build_train_dataloader(cfg, rank, world_size):
    """Training loader: every batch has one resolution, a number of views drawn from
    `train.image_num_range` and floor(max_img_per_gpu / num_views) samples; samples are sharded over
    ranks by the sampler."""
    resolutions = find_resolutions(cfg.train.aspect_ratio_range, cfg.train.pixel_count_range)
    print(f"[dataloader] {len(resolutions)} training resolutions, e.g. {resolutions[::max(len(resolutions) // 5, 1)]}")
    datasets, weights = build_datasets(cfg, resolution=resolutions, split="train", augment=True)
    dataset = MixedDataset(cfg.train.length, datasets, weights)
    dataset.set_epoch(0, cfg.train.base_seed)

    image_num_range = cfg.train.image_num_range
    max_img_per_gpu = cfg.train.max_img_per_gpu
    needed = (max_img_per_gpu // image_num_range[0]) * cfg.train.iters_per_epoch
    assert needed < len(dataset) // world_size, f"train.length too small ({needed} samples per rank needed)"

    sampler = DynamicDistributedSampler(dataset, num_replicas=world_size, rank=rank, seed=cfg.train.base_seed,
                                        shuffle=True, drop_last=True)
    batch_sampler = DynamicBatchSampler(sampler, len(resolutions), image_num_range,
                                        seed=cfg.train.base_seed, max_img_per_gpu=max_img_per_gpu, rank=rank)
    workers = cfg.train.num_workers
    return DataLoader(dataset, batch_sampler=batch_sampler, num_workers=workers, pin_memory=True,
                      persistent_workers=workers > 0, prefetch_factor=2 if workers else None,
                      worker_init_fn=_seed_worker, collate_fn=collate_views)


class SeededSequenceView(Dataset):
    """Evaluation view of a dataset over `indices`, one sequence per item. The dataset rng is reseeded
    per index so that the same frames are drawn every time, and a sequence that fails to load returns
    None instead of a substitute."""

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
        return views if views[0]["idx"][0] == idx else None


def _collate_skip_failed(batch):
    batch = [b for b in batch if b is not None]
    return collate_views(batch) if batch else None


def build_val_dataloader(cfg, rank, world_size):
    """Validation loader over the held-out sequences of all datasets: one sequence per batch, sharded
    over ranks; failed sequences yield None."""
    datasets, _ = build_datasets(cfg, resolution=cfg.val.resolution, split="val", frame_num=cfg.val.num_views)
    dataset = ConcatDataset([SeededSequenceView(d, range(len(d))) for d in datasets])
    dataset = Subset(dataset, range(rank, len(dataset), world_size))
    return DataLoader(dataset, batch_size=1, shuffle=False, num_workers=cfg.val.num_workers,
                      collate_fn=_collate_skip_failed)
