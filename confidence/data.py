from copy import copy
import json
import random
from types import MethodType
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from confidence.common import ACCUM, SEED

NAMES = (
    "Omniworld",
    "Hypersim",
    "VirtualKitti",
    "TartanAirV2",
    "Syn4D",
    "MegaSynth",
    "DynamicReplica",
    "EDEN",
    "MVS-Synth",
    "TartanGround",
    "ScanNetPP",
    "ARKitScenes",
    "ScanNet",
    "MatrixCity",
)


def clean_views(self, *args, **kwargs):
    views = self._confidence_get_views(*args, **kwargs)
    for view in views:
        view["confidence_rgb"] = (
            torch.from_numpy(np.asarray(view["img"]).copy()).permute(2, 0, 1).float()
            / 255
        )
    return views


class PairedDataset(Dataset):
    def __init__(self, datasets, manifest, split):
        from torchvision.transforms import ToTensor

        self.children = {}
        for name in NAMES:
            source = datasets[name]
            child = copy(source)
            indices = manifest["datasets"][name][split]
            child.records = [source.records[i] for i in indices]
            child._confidence_get_views = child._get_views
            child._get_views = MethodType(clean_views, child)
            if split == "validation":
                child.transform, child.aug_crop, child.aug_focal = (
                    ToTensor(),
                    False,
                    False,
                )
            self.children[name] = child
        self.manifest, self.split = (manifest, split)

    def __len__(self):
        return sum((len(c) for c in self.children.values()))

    def __getitem__(self, key):
        from datasets.sampling import seed_augmentations, validate_intrinsics

        name, index, res, frames, seed = key
        child = self.children[name]
        for attempt in range(8):
            draw_seed = seed + attempt * 100003
            child._rng = np.random.default_rng(draw_seed)
            seed_augmentations(child.transform, draw_seed)
            np_state, py_state = (np.random.get_state(), random.getstate())
            try:
                with torch.random.fork_rng(devices=[]):
                    np.random.seed(draw_seed % 2**32)
                    random.seed(draw_seed)
                    torch.manual_seed(draw_seed)
                    views = child[index, res, frames]
                if len(views) != frames:
                    raise ValueError("Wrong frame count")
                for view in views:
                    validate_intrinsics(view["camera_intrinsics"])
                    if (
                        not view.get("has_geometry", True)
                        or not np.asarray(view["valid_mask"]).any()
                    ):
                        raise ValueError("Geometry supervision missing")
                    view["confidence_dataset"] = name
                return views
            except (
                ValueError,
                RuntimeError,
                AssertionError,
                FileNotFoundError,
            ) as error:
                if self.split == "validation" or attempt == 7:
                    raise
                print("CONF_DATA_RETRY", name, index, type(error).__name__, flush=True)
                index = int(np.random.default_rng(draw_seed).integers(len(child)))
            finally:
                np.random.set_state(np_state)
                random.setstate(py_state)
        raise RuntimeError("Unreachable data recovery")


class PairSampler(Sampler):
    def __init__(self, dataset, steps, rank=0, accumulation=ACCUM, start=0):
        self.dataset, self.steps, self.rank = (dataset, steps, rank)
        self.accumulation, self.start = (accumulation, start)

    def __len__(self):
        return (self.steps - self.start) * self.accumulation

    def __iter__(self):
        probs = [self.dataset.manifest["sampling"][n] for n in NAMES]
        for step in range(self.start, self.steps):
            for slot in range(self.accumulation):
                rng = np.random.default_rng(
                    np.random.SeedSequence([SEED, step, slot, self.rank])
                )
                name = str(rng.choice(NAMES, p=probs))
                frames = int(rng.integers(2, 25))
                yield [
                    (
                        name,
                        int(rng.integers(len(self.dataset.children[name]))),
                        int(rng.integers(len(self.dataset.manifest["resolutions"]))),
                        frames,
                        int(rng.integers(2**31)),
                    )
                ]


def loader(dataset, steps, rank=0, start=0, workers=2):
    from datasets.loading import TrainingLoader

    sampler = PairSampler(dataset, steps, rank, start=start)
    return TrainingLoader(dataset, sampler, dataset.children[NAMES[0]], workers)


def tensors(views, device):
    from confidence.core import backproject

    def stack(key):
        return torch.stack([torch.as_tensor(v[key]) for v in views], dim=1).to(device)

    images, rgb = (stack("img").float(), stack("confidence_rgb").float())
    gt = backproject(stack("depthmap"), stack("camera_intrinsics"))
    valid = stack("valid_mask").bool()
    return (images, rgb, gt, valid)


def validation_keys(manifest):
    resolutions = manifest["resolutions"]
    res = min(
        range(len(resolutions)),
        key=lambda i: abs(resolutions[i][0] * resolutions[i][1] - 180000),
    )
    for name in NAMES:
        count = len(manifest["datasets"][name]["validation"])
        for j, frames in enumerate((2, 5, 10, 24)):
            yield (name, min(count - 1, j * count // 4), res, frames, 802600 + j)


def cached_inventory():
    import os
    from datasets.snapshot import load_mixture, PACKAGE
    from datasets.eligible import eligible_base

    mixture = load_mixture(os.environ["OPENVGL_DATA_ROOT"])
    original = dict(zip(mixture.names, mixture.datasets))
    children = {name: eligible_base(original[name]) for name in NAMES}
    manifest = json.loads((PACKAGE / "manifests/confidence_split.json").read_text())
    return (children, manifest)
