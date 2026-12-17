import numpy as np
from torch.utils.data import Sampler
from datasets.multiview import SeededMixture
from datasets.omniworld_game import OmniWorldGameDataset


def validate_intrinsics(intrinsics):
    k = np.asarray(intrinsics)
    if k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or (k[1, 1] <= 0):
        raise ValueError(
            "Invalid camera calibration: nonfinite or nonpositive focal length"
        )


class ValidIntrinsicsOmniWorld(OmniWorldGameDataset):

    def _crop_resize_if_necessary(self, image, depthmap, intrinsics, *args, **kwargs):
        validate_intrinsics(intrinsics)
        return super()._crop_resize_if_necessary(
            image, depthmap, intrinsics, *args, **kwargs
        )


def seed_augmentations(transform, seed):
    stack, seen, counter = ([transform], set(), 0)
    while stack:
        item = stack.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(getattr(item, "rng", None), np.random.Generator):
            item.rng = np.random.default_rng(
                np.random.SeedSequence([seed, 8129, counter])
            )
            counter += 1
        stack.extend(reversed(getattr(item, "transforms", [])))


class SampledMixture(SeededMixture):

    def __getitem__(self, key):
        child_index, index, res, frames, seed, mono = key
        if mono or not 2 <= frames <= 24:
            raise ValueError(
                "Multi-view training is exclusively 2-24-view multiview training"
            )
        child = self.mixture.datasets[child_index]
        base = child
        while hasattr(base, "dataset"):
            base = base.dataset
        retry = np.random.default_rng(np.random.SeedSequence([seed, 314159]))
        for attempt in range(8):
            draw_seed = seed if not attempt else int(retry.integers(2**31))
            seed_augmentations(base.transform, draw_seed)
            views = super().__getitem__((child_index, index, res, frames, draw_seed, 0))
            try:
                for view in views:
                    validate_intrinsics(view["camera_intrinsics"])
                return views
            except ValueError as error:
                failed = index
                index = (
                    (index + int(retry.integers(1, len(child)))) % len(child)
                    if len(child) > 1
                    else index
                )
                base._record_data_recovery(
                    failed_idx=failed,
                    replacement_idx=index,
                    resolution=self.mixture._resolutions[res],
                    error=error,
                )
        raise ValueError("Eight invalid-calibration draws from one dataset; stopping")


class MultiViewSampler(Sampler):

    def __init__(
        self, mixture, resolutions, steps, seed=666, rank=0, offset=0, accumulation=10
    ):
        self.mixture, self.resolutions = (mixture, int(resolutions))
        self.steps, self.seed, self.rank, self.offset = (
            int(steps),
            int(seed),
            int(rank),
            int(offset),
        )
        self.names = list(mixture.names)
        self.mv = list(range(len(self.names)))
        weights = np.sqrt(np.asarray(mixture.dataset_lengths, float)) * np.asarray(
            mixture.sampling_multipliers
        )
        self.mv_p = weights / weights.sum()
        self.accumulation = int(accumulation)
        self.start_step = 0
        if self.accumulation <= 0:
            raise ValueError("Accumulation must be positive")

    def __len__(self):
        return (self.steps - self.start_step) * self.accumulation

    def __iter__(self):
        for step in range(self.offset + self.start_step, self.offset + self.steps):
            for slot in range(self.accumulation):
                clock = step * self.accumulation + slot
                rng = np.random.default_rng(
                    np.random.SeedSequence([self.seed, self.rank, clock, 0])
                )
                shared = np.random.default_rng(
                    np.random.SeedSequence([self.seed, clock, 0, 999])
                )
                frames = int(shared.integers(2, 25))
                res = int(rng.integers(self.resolutions))
                chosen = rng.choice(self.mv, size=24 // frames, p=self.mv_p)
                yield [
                    (
                        int(i),
                        int(rng.integers(self.mixture.dataset_lengths[i])),
                        res,
                        frames,
                        int(rng.integers(2**31)),
                        0,
                    )
                    for i in chosen
                ]
