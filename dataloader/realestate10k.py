"""RealEstate10K (https://google.github.io/realestate10k/), with the frames extracted as in LVSM / pixelSplat.

    <data_root>/train/metadata/<sequence>.json     {"frames": [{"image_path": ...}, ...]}
    <data_root>/train/images/<sequence>/*.png
    <data_root>/train/full_list.txt                optional: one metadata path per line

Only `image_path` is read from the metadata. A path that does not exist on this machine is looked up
as <data_root>/train/images/<sequence>/<file name>.
"""
import json
import os

from .base import SequenceDataset


class RealEstate10KDataset(SequenceDataset):
    name = "realestate10k"

    def __init__(self, strides=(8, 10, 12, 14, 16, 18, 20), min_frames=1, subset="train", **kwargs):
        self.subset = subset
        super().__init__(strides=strides, min_frames=min_frames, **kwargs)

    def list_sequences(self):
        root = os.path.join(self.data_root, self.subset)
        full_list = os.path.join(root, "full_list.txt")
        if os.path.exists(full_list):
            with open(full_list) as f:
                return [os.path.splitext(os.path.basename(line.strip()))[0] for line in f if "metadata/" in line]
        return sorted(f[:-len(".json")] for f in os.listdir(os.path.join(root, "metadata")) if f.endswith(".json"))

    def list_frames(self, sequence):
        root = os.path.join(self.data_root, self.subset)
        with open(os.path.join(root, "metadata", sequence + ".json")) as f:
            paths = [frame["image_path"] for frame in json.load(f)["frames"]]
        if paths and not os.path.exists(paths[0]):
            paths = [os.path.join(root, "images", sequence, os.path.basename(p)) for p in paths]
        return paths
