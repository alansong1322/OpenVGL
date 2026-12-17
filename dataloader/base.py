"""Image-only multi-view datasets: a sample is `frame_num` frames of one sequence.

No camera or depth annotation is used: the flow supervision comes from the UFM teacher. A dataset
only has to say which sequences it has and which frames a sequence has (see `SequenceDataset`).
Indices are tuples (idx, resolution_idx, frame_num) produced by `DynamicBatchSampler`.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from omegaconf import OmegaConf
from PIL import Image

from .transforms import ImgToTensor, JitterJpegLossBlurring, bicubic, lanczos


def crop_resize(image, resolution):
    """Rescale so that the image covers `resolution` (width, height), then center-crop to it."""
    target = np.array(resolution)
    scale = max(target / np.array(image.size)) + 1e-8
    size = np.floor(np.array(image.size) * scale).astype(int)
    image = image.resize(tuple(size), resample=lanczos if scale < 1 else bicubic)
    left, top = int((size[0] - target[0]) / 2), int((size[1] - target[1]) / 2)
    return image.crop((left, top, left + int(target[0]), top + int(target[1])))


def sample_frames(num_frames, num_to_load, stride, rng):
    """`num_to_load` frame indices with the given stride around a random frame, extending forward
    first and then backward. A sequence that is too short for that is completed with random frames
    from in between."""
    start = int(rng.integers(num_frames))
    idxs = [start]
    while len(idxs) < num_to_load and idxs[-1] + stride < num_frames:
        idxs.append(idxs[-1] + stride)
    first = start
    while len(idxs) < num_to_load and first - stride >= 0:
        first -= stride
        idxs.append(first)
    left = num_to_load - len(idxs)
    if left > 0:
        pool = [i for i in range(min(idxs), max(idxs) + 1) if i not in idxs] or idxs
        idxs.extend(int(i) for i in rng.choice(pool, left, replace=len(pool) < left))
    return idxs


def list_dirs(folder):
    """Sorted names of the sub-folders of `folder`."""
    return sorted(e.name for e in os.scandir(folder) if e.is_dir())


def list_images(folder, prefix="", suffix=".jpg"):
    """Sorted paths of the images in `folder` (empty if the folder does not exist)."""
    if not os.path.isdir(folder):
        return []
    return [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.startswith(prefix) and f.endswith(suffix)]


class SequenceDataset:
    """Base class. A dataset defines `name`, `list_sequences` and `list_frames`."""

    name = None

    def __init__(
        self,
        data_root,
        resolution,               # list of (width, height)
        split="train",            # 'val': `num_val_sequences` random sequences, 'train': all the others
        num_val_sequences=100,
        split_seed=0,
        frame_num=8,              # overridden per batch by the sampler
        strides=(2, 3, 4),        # stride between the frames of a sample, drawn per sample
        min_frames=24,            # shorter sequences are left out (<= 1: sequences are not scanned)
        augment=False,            # photometric augmentation (color jitter, JPEG, blur)
        shuffle=True,             # shuffle the order of the returned views
        seed=2024,
        num_scan_workers=16,      # threads that count the frames of the sequences
    ):
        assert split in ("train", "val")
        self.data_root = data_root
        self.frame_num = frame_num
        self.strides = list(strides)
        self.transform = JitterJpegLossBlurring if augment else ImgToTensor
        self.shuffle = shuffle
        self._rng = np.random.default_rng(seed)
        if OmegaConf.is_config(resolution):
            resolution = OmegaConf.to_object(resolution)
        self._resolutions = [[int(w), int(h)] for w, h in resolution]

        sequences = list(self.list_sequences())
        if min_frames > 1:
            with ThreadPoolExecutor(num_scan_workers) as pool:
                counts = list(pool.map(lambda s: len(self.list_frames(s)), sequences, chunksize=64))
            sequences = [s for s, n in zip(sequences, counts) if n >= min_frames]
        assert len(sequences) > num_val_sequences, f"only {len(sequences)} sequences found in {data_root}"
        num_found = len(sequences)

        # a numpy array instead of a python list avoids the copy-on-read memory growth of dataloader
        # workers (https://github.com/pytorch/pytorch/issues/13246)
        sequences = np.array(sequences)[np.random.default_rng(split_seed).permutation(num_found)]
        self.sequences = np.sort(sequences[:num_val_sequences] if split == "val" else sequences[num_val_sequences:])
        print(f"[{self.name}] {len(self.sequences)} {split} sequences (of {num_found} with at least {min_frames} "
              f"frames) in {data_root}", flush=True)

    def list_sequences(self):
        """Names of all sequences under `self.data_root`."""
        raise NotImplementedError

    def list_frames(self, sequence):
        """Paths of the frames of a sequence, in temporal order."""
        raise NotImplementedError

    def __len__(self):
        return len(self.sequences)

    def _get_views(self, idx, resolution, rng):
        scene = str(self.sequences[idx])
        frames = self.list_frames(scene)
        stride = int(rng.choice(self.strides))
        views = []
        for frame_idx in sample_frames(len(frames), self.frame_num, stride, rng):
            image = Image.open(frames[frame_idx]).convert("RGB")
            views.append(dict(img=crop_resize(image, resolution), dataset=self.name, label=scene,
                              instance=str(frame_idx)))
        return views

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            idx, res_idx, self.frame_num = idx
        else:
            res_idx = 0
        resolution = self._resolutions[res_idx]

        error = None
        for _ in range(10):
            try:
                views = self._get_views(idx, resolution, self._rng)
                if self.shuffle:
                    self._rng.shuffle(views)
                for v, view in enumerate(views):
                    view["idx"] = (idx, res_idx, v)
                    view["img"] = self.transform(view["img"])
                return views
            except Exception as e:
                error = e
                print(f"Failed to load {self.name}-{idx} ({self.sequences[idx]}): {e}", flush=True)
                # redraw another sequence (never the failing one)
                if len(self) > 1:
                    idx = (idx + 1 + int(self._rng.integers(0, len(self) - 1))) % len(self)
        raise error
