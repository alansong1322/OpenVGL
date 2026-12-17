"""Batch sampler with a dynamic number of views (adapted from VGGT).

Every batch draws a number of views N uniformly from `image_num_range` (shared by all ranks) and
holds floor(max_img_per_gpu / N) samples, so each GPU always sees about `max_img_per_gpu` images.
"""
from typing import Optional

import numpy as np
from torch.utils.data import DistributedSampler, Sampler


class DynamicBatchSampler(Sampler):
    """
    A custom batch sampler that dynamically adjusts batch size, aspect ratio, and image number
    for each sample. Batches within a sample share the same aspect ratio and image number.
    """
    def __init__(self,
                 sampler,
                 resolution_num,
                 image_num_range,
                 epoch=0,
                 seed=42,
                 rank=0,
                 max_img_per_gpu=48):
        """
        Initializes the dynamic batch sampler.

        Args:
            sampler: Instance of DynamicDistributedSampler.
            aspect_ratio_range: List containing [min_aspect_ratio, max_aspect_ratio].
            image_num_range: List containing [min_images, max_images] per sample.
            epoch: Current epoch number.
            seed: Random seed for reproducibility.
            max_img_per_gpu: Maximum number of images to fit in GPU memory.
        """
        self.sampler = sampler
        self.resolution_num = resolution_num
        self.image_num_range = image_num_range
        
        # Uniformly sample from the range of possible image numbers
        # For any image number, the weight is 1.0 (uniform sampling). You can set any different weights here.
        self.image_num_weights = {num_images: 1.0 for num_images in range(image_num_range[0], image_num_range[1]+1)}

        # Possible image numbers, e.g., [2, 3, 4, ..., 24]
        self.possible_nums = np.array([n for n in self.image_num_weights.keys()
                                       if self.image_num_range[0] <= n <= self.image_num_range[1]])
        
        # Normalize weights for sampling
        weights = [self.image_num_weights[n] for n in self.possible_nums]
        self.normalized_weights = np.array(weights) / sum(weights)

        # Maximum image number per GPU
        self.max_img_per_gpu = max_img_per_gpu

        self.rank = rank

        # Set the epoch for the sampler
        self.set_epoch(epoch + seed)


    def set_epoch(self, epoch, base_seed=777):
        """
        Sets the epoch for this sampler, affecting the random sequence.

        Args:
            epoch: The epoch number.
        """
        self.epoch = epoch
        if hasattr(self.sampler, "set_epoch"):
            self.sampler.set_epoch(epoch)
        self.rng_rank = np.random.default_rng(epoch * 100 + base_seed + self.rank)
        self.rng = np.random.default_rng(epoch * 100 + base_seed)

    def __iter__(self):
        """
        Yields batches of samples with synchronized dynamic parameters.

        Returns:
            Iterator yielding batches of indices with associated parameters.
        """
        sampler_iterator = iter(self.sampler)

        while True:
            try:
                # Sample random image number and aspect ratio
                random_image_num = int(self.rng.choice(self.possible_nums, p=self.normalized_weights))             # image number (batch size) should be the same (avoid one rank stop early)
                resolution_idx = self.rng_rank.choice(self.resolution_num)                            # resolution can different between different rank

                # Update sampler parameters
                self.sampler.update_parameters(
                    resolution_idx=resolution_idx,
                    image_num=random_image_num
                )

                # Calculate batch size based on max images per GPU and current image number
                batch_size = self.max_img_per_gpu / random_image_num
                batch_size = np.floor(batch_size).astype(int)
                batch_size = max(1, batch_size)  # Ensure batch size is at least 1

                # Collect samples for the current batch
                current_batch = []
                for _ in range(batch_size):
                    try:
                        item = next(sampler_iterator)  # item is (idx, aspect_ratio, image_num)
                        current_batch.append(item)
                    except StopIteration:
                        break  # No more samples

                if not current_batch:
                    break  # No more data to yield

                yield current_batch

            except StopIteration:
                break  # End of sampler's iterator

    def __len__(self):
        # Return a large dummy length
        # return 1000000
        return len(self.sampler) // self.image_num_range[0]            # dummy value because of dynamic batchsize


class DynamicDistributedSampler(DistributedSampler):
    """
    Extends PyTorch's DistributedSampler to include dynamic aspect_ratio and image_num
    parameters, which can be passed into the dataset's __getitem__ method.
    """
    def __init__(
        self,
        dataset,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        shuffle: bool = False,
        seed: int = 0,
        drop_last: bool = False,
    ):
        super().__init__(
            dataset,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=shuffle,
            seed=seed,
            drop_last=drop_last
        )

        self.resolution_idx = None
        self.image_num = None

    def __iter__(self):
        """
        Yields a sequence of (index, image_num, aspect_ratio).
        Relies on the parent class's logic for shuffling/distributing
        the indices across replicas, then attaches extra parameters.
        """
        indices_iter = super().__iter__()

        for idx in indices_iter:
            yield (idx, self.resolution_idx, self.image_num)

    def update_parameters(self, resolution_idx, image_num):
        """
        Updates dynamic parameters for each new epoch or iteration.

        Args:
            aspect_ratio: The aspect ratio to set.
            image_num: The number of images to set.
        """
        self.resolution_idx = resolution_idx
        self.image_num = image_num

class PairBatchSampler(Sampler):
    """Fixed-size batches of (index, resolution_idx), sharded over ranks.

    Every epoch shuffles the indices with seed + epoch and draws one resolution per global batch, so
    all images of a batch share one shape and all ranks run the same number of steps.
    """

    def __init__(self, dataset_size, batch_size, num_resolutions, world_size=1, rank=0, shuffle=True, seed=42):
        self.dataset_size = dataset_size
        self.batch_size = batch_size
        self.num_resolutions = max(1, num_resolutions)
        self.world_size = world_size
        self.rank = rank
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self.num_batches = dataset_size // batch_size // world_size
        assert self.num_batches > 0, f"{dataset_size} samples cannot fill a batch of {batch_size} on {world_size} ranks"

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        indices = np.arange(self.dataset_size)
        if self.shuffle:
            rng.shuffle(indices)
        resolution_ids = rng.integers(self.num_resolutions, size=self.num_batches * self.world_size)
        for b in range(self.num_batches):
            g = b * self.world_size + self.rank
            chunk = indices[g * self.batch_size:(g + 1) * self.batch_size]
            yield [(int(i), int(resolution_ids[g])) for i in chunk]
