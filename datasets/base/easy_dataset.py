import numpy as np
from datasets.base.batched_sampler import BatchedRandomSampler


class EasyDataset:

    def __add__(self, other):
        return CatDataset([self, other])

    def __rmul__(self, factor):
        return MulDataset(factor, self)

    def __rmatmul__(self, factor):
        return ResizedDataset(factor, self)

    def set_epoch(self, epoch, base_seed=None):
        pass

    def make_sampler(
        self,
        batch_size,
        shuffle=True,
        world_size=1,
        rank=0,
        drop_last=True,
        frame_num_list=None,
    ):
        if not shuffle:
            raise NotImplementedError()
        num_of_aspect_ratios = len(self._resolutions)
        return BatchedRandomSampler(
            self,
            batch_size,
            num_of_aspect_ratios,
            world_size=world_size,
            rank=rank,
            drop_last=drop_last,
            frame_num_list=frame_num_list,
        )


class FilteredDataset(EasyDataset):

    def __init__(self, dataset, excluded_indices):
        if not isinstance(dataset, EasyDataset):
            raise TypeError("FilteredDataset child must inherit EasyDataset")
        excluded = sorted({int(index) for index in excluded_indices})
        if any((index < 0 or index >= len(dataset) for index in excluded)):
            raise IndexError("FilteredDataset exclusion is outside the dataset")
        excluded_set = set(excluded)
        self.dataset = dataset
        self.excluded_indices = tuple(excluded)
        self._indices = np.asarray(
            [index for index in range(len(dataset)) if index not in excluded_set],
            dtype=np.int64,
        )
        if not len(self._indices):
            raise ValueError("FilteredDataset cannot exclude every record")

    def __len__(self):
        return len(self._indices)

    def __repr__(self):
        return f"FilteredDataset({repr(self.dataset)}, excluded={len(self.excluded_indices)})"

    def set_epoch(self, epoch, base_seed=None):
        self.dataset.set_epoch(epoch, base_seed)

    def __getitem__(self, index):
        extra = ()
        if isinstance(index, tuple):
            index, *extra = index
        index = int(index)
        if not 0 <= index < len(self):
            raise IndexError(index)
        mapped = int(self._indices[index])
        if extra:
            return self.dataset[(mapped, *extra)]
        return self.dataset[mapped]

    @property
    def _resolutions(self):
        return self.dataset._resolutions


class MulDataset(EasyDataset):
    multiplicator: int

    def __init__(self, multiplicator, dataset):
        assert isinstance(multiplicator, int) and multiplicator > 0
        self.multiplicator = multiplicator
        self.dataset = dataset

    def __len__(self):
        return self.multiplicator * len(self.dataset)

    def __repr__(self):
        return f"{self.multiplicator}*{repr(self.dataset)}"

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            if len(idx) == 2:
                idx, other = idx
                return self.dataset[idx // self.multiplicator, other]
            elif len(idx) == 3:
                idx, other1, other2 = idx
                return self.dataset[idx // self.multiplicator, other1, other2]
        else:
            return self.dataset[idx // self.multiplicator]

    @property
    def _resolutions(self):
        return self.dataset._resolutions


class ResizedDataset(EasyDataset):
    new_size: int

    def __init__(self, new_size, dataset):
        assert isinstance(new_size, int) and new_size > 0
        self.new_size = new_size
        self.dataset = dataset

    def __len__(self):
        return self.new_size

    def __repr__(self):
        size_str = str(self.new_size)
        for i in range((len(size_str) - 1) // 3):
            sep = -4 * i - 3
            size_str = size_str[:sep] + "_" + size_str[sep:]
        return f"{size_str} @ {repr(self.dataset)}"

    def set_epoch(self, epoch, base_seed=None):
        if base_seed is None:
            print(
                "[ResizedDataset] Warning: It is recommended to provide a `base_seed` when loading pre-trained weights trained on the same dataset. Otherwise, without a base_seed, data point shuffling and dataset resizing may remain identical across training runs."
            )
            base_seed = 777
        rng = np.random.default_rng(seed=epoch + base_seed)
        perm = rng.permutation(len(self.dataset))
        shuffled_idxs = np.concatenate(
            [perm] * (1 + (len(self) - 1) // len(self.dataset))
        )
        self._idxs_mapping = shuffled_idxs[: self.new_size]
        assert len(self._idxs_mapping) == self.new_size

    def __getitem__(self, idx):
        assert hasattr(
            self, "_idxs_mapping"
        ), "You need to call dataset.set_epoch() to use ResizedDataset.__getitem__()"
        if isinstance(idx, tuple):
            if len(idx) == 2:
                idx, other = idx
                return self.dataset[self._idxs_mapping[idx], other]
            elif len(idx) == 3:
                idx, other1, other2 = idx
                return self.dataset[self._idxs_mapping[idx], other1, other2]
        else:
            return self.dataset[self._idxs_mapping[idx]]

    @property
    def _resolutions(self):
        return self.dataset._resolutions


class CatDataset(EasyDataset):

    def __init__(self, datasets):
        for dataset in datasets:
            assert isinstance(dataset, EasyDataset)
        self.datasets = datasets
        self._cum_sizes = np.cumsum([len(dataset) for dataset in datasets])

    def __len__(self):
        return self._cum_sizes[-1]

    def __repr__(self):
        return " + ".join(
            (
                repr(dataset).replace(
                    ",transform=Compose( ToTensor() Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)))",
                    "",
                )
                for dataset in self.datasets
            )
        )

    def set_epoch(self, epoch, base_seed=None):
        for dataset in self.datasets:
            dataset.set_epoch(epoch, base_seed)

    def __getitem__(self, idx):
        other = None
        if isinstance(idx, tuple):
            if len(idx) == 2:
                idx, other = idx
                other = [other]
            elif len(idx) == 3:
                idx, other1, other2 = idx
                other = [other1, other2]
        if not 0 <= idx < len(self):
            raise IndexError()
        db_idx = np.searchsorted(self._cum_sizes, idx, "right")
        dataset = self.datasets[db_idx]
        new_idx = idx - (self._cum_sizes[db_idx - 1] if db_idx > 0 else 0)
        if other is not None:
            new_idx = (new_idx, *other)
        return dataset[new_idx]

    @property
    def _resolutions(self):
        resolutions = self.datasets[0]._resolutions
        for dataset in self.datasets[1:]:
            assert (dataset._resolutions == resolutions).all()
        return resolutions


class DatasetMixture(EasyDataset):

    def __init__(self, datasets, names, epoch_size, sampling_multipliers=None):
        if not datasets:
            raise ValueError("DatasetMixture requires at least one dataset")
        if len(datasets) != len(names):
            raise ValueError("Dataset names and instances must have equal length")
        for dataset in datasets:
            if not isinstance(dataset, EasyDataset):
                raise TypeError("DatasetMixture children must inherit EasyDataset")
            if len(dataset) <= 0:
                raise ValueError("DatasetMixture children must be non-empty")
        if int(epoch_size) <= 0:
            raise ValueError("DatasetMixture epoch_size must be positive")
        self.datasets = list(datasets)
        self.names = list(names)
        self.epoch_size = int(epoch_size)
        if sampling_multipliers is None:
            sampling_multipliers = [1.0] * len(self.datasets)
        if len(sampling_multipliers) != len(self.datasets):
            raise ValueError("Sampling multipliers and datasets must have equal length")
        self.sampling_multipliers = [float(value) for value in sampling_multipliers]
        if not np.isfinite(self.sampling_multipliers).all() or any(
            (value <= 0 for value in self.sampling_multipliers)
        ):
            raise ValueError("Sampling multipliers must be finite and positive")

    def __len__(self):
        return self.epoch_size

    def __repr__(self):
        members = ", ".join(
            (
                f"{name}={len(dataset)}"
                for (name, dataset) in zip(self.names, self.datasets)
            )
        )
        return f"DatasetMixture({members}; epoch_size={self.epoch_size})"

    def set_epoch(self, epoch, base_seed=None):
        for dataset in self.datasets:
            dataset.set_epoch(epoch, base_seed)

    def __getitem__(self, index):
        if not isinstance(index, tuple) or len(index) != 4:
            raise TypeError(
                "DatasetMixture expects (dataset_idx, sample_idx, resolution_idx, frame_num)"
            )
        dataset_idx, sample_idx, resolution_idx, frame_num = index
        dataset_idx = int(dataset_idx)
        sample_idx = int(sample_idx)
        if not 0 <= dataset_idx < len(self.datasets):
            raise IndexError(f"Invalid child dataset index: {dataset_idx}")
        dataset = self.datasets[dataset_idx]
        if not 0 <= sample_idx < len(dataset):
            raise IndexError(
                f"Invalid sample index {sample_idx} for {self.names[dataset_idx]}"
            )
        return dataset[sample_idx, resolution_idx, frame_num]

    @property
    def dataset_lengths(self):
        return [len(dataset) for dataset in self.datasets]

    @property
    def _resolutions(self):
        resolutions = self.datasets[0]._resolutions
        for dataset in self.datasets[1:]:
            assert (dataset._resolutions == resolutions).all()
        return resolutions
