from collections import deque
from functools import partial
import json
import numpy as np
from torch.utils.data import DataLoader
from datasets.sampling import MultiViewSampler
from datasets.scale_reference import TrainingDataset
from datasets.real_scenes import collate_views
from datasets.snapshot import PACKAGE, load_mixture


def _collate(batch, generators):
    return collate_views(batch), [rng.bit_generator.state for rng in generators]


def _restore_worker(worker_id, generators, states):
    if states:
        for rng, state in zip(generators, states[worker_id]):
            rng.bit_generator.state = state


class TrainingLoader(DataLoader):
    """Preserve the shared color, JPEG and blur streams across restarts."""

    def __init__(self, dataset, sampler, child, workers):
        while hasattr(child, "dataset"):
            child = child.dataset
        transforms = child.transform.func.transforms
        self.generators = [t.rng for t in transforms if hasattr(t, "rng")]
        self.states = deque(maxlen=max(1, workers))
        super().__init__(
            dataset,
            batch_sampler=sampler,
            num_workers=workers,
            persistent_workers=bool(workers),
            pin_memory=True,
            collate_fn=partial(_collate, generators=self.generators),
            worker_init_fn=partial(
                _restore_worker, generators=self.generators, states=self.states
            ),
        )

    def __iter__(self):
        if not self.num_workers:
            _restore_worker(0, self.generators, self.states)
        for batch, state in super().__iter__():
            # In-order delivery puts the next worker first after a full round.
            # Capture only consumed batches, excluding prefetched samples.
            self.states.append(state)
            yield batch

    def state_dict(self):
        return list(self.states)

    def load_state_dict(self, states):
        self.states.clear()
        self.states.extend(states)


def create_loader(data_root, config, rank=0):
    mixture = load_mixture(data_root)
    recipe = json.loads((PACKAGE / "manifests/mixture.json").read_text())
    sampler = MultiViewSampler(
        mixture,
        len(mixture._resolutions),
        config["steps"],
        seed=config["sampler_seed"],
        rank=rank,
        offset=config["offset"],
        accumulation=config["accumulation"],
    )
    sampler.mv_p = np.array([recipe["probabilities"][name] for name in mixture.names])
    return TrainingLoader(
        TrainingDataset(mixture), sampler, mixture.datasets[0], config["workers"]
    )
