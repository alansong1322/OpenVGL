"""AerialMegaDepth (https://github.com/kvuong2711/aerial-megadepth), preprocessed with the official script.

    <data_root>/<scene>/<image>.jpg
    <data_root>/aerial_megadepth_train_part1.npz      the official pairs: 'scenes', 'images', 'pairs'

The images of a scene are not a video: the views of a sample are drawn by walking the graph of the official
co-visible pairs, so that every view is paired with at least one other view of the sample.
"""
import os

import numpy as np
from PIL import Image

from .base import SequenceDataset, crop_resize


class AerialMegaDepthDataset(SequenceDataset):
    name = "aerialmegadepth"

    def __init__(self, data_root, pairs_file=None, min_frames=8, **kwargs):
        pairs_file = pairs_file or os.path.join(data_root, "aerial_megadepth_train_part1.npz")
        with np.load(pairs_file, allow_pickle=True) as data:
            self._scenes = [str(s) for s in data["scenes"]]
            self._images = np.array([str(i) for i in data["images"]])
            pairs = data["pairs"]
        if pairs.dtype.names:    # rows are (scene_id, im1_id, im2_id, score)
            scene, im1, im2 = (pairs[k].astype(np.int64) for k in ("scene_id", "im1_id", "im2_id"))
        else:
            scene, im1, im2 = (pairs[:, k].astype(np.int64) for k in range(3))
        # both directions of every pair, sorted by (scene, source image)
        scene, src, dst = np.concatenate([scene, scene]), np.concatenate([im1, im2]), np.concatenate([im2, im1])
        order = np.lexsort((src, scene))
        scene, self._src, self._dst = scene[order], src[order].astype(np.int32), dst[order].astype(np.int32)
        ids = np.unique(scene)
        starts, ends = np.searchsorted(scene, ids, "left"), np.searchsorted(scene, ids, "right")
        self._range = {self._scenes[i]: (int(a), int(b)) for i, a, b in zip(ids, starts, ends)}
        super().__init__(data_root=data_root, min_frames=min_frames, **kwargs)

    def _path(self, scene, image_id):
        return os.path.join(self.data_root, scene, self._images[image_id] + ".jpg")

    def list_sequences(self):
        return [s for s in self._range if os.path.isdir(os.path.join(self.data_root, s))]

    def list_frames(self, sequence):
        lo, hi = self._range[sequence]
        return [self._path(sequence, i) for i in np.unique(self._src[lo:hi])]

    def _get_views(self, idx, resolution, rng):
        scene = str(self.sequences[idx])
        lo, hi = self._range[scene]
        src, dst = self._src[lo:hi], self._dst[lo:hi]
        ids = [int(rng.choice(src))]
        while len(ids) < self.frame_num:
            for anchor in rng.permutation(ids):    # a new image that is paired with one already drawn
                new = dst[np.searchsorted(src, anchor, "left"):np.searchsorted(src, anchor, "right")]
                new = new[~np.isin(new, ids)]
                if len(new):
                    break
            else:                                  # none left: any other image of the scene
                new = np.setdiff1d(src, ids)
                new = new if len(new) else src
            ids.append(int(rng.choice(new)))
        return [dict(img=crop_resize(Image.open(self._path(scene, i)).convert("RGB"), resolution), dataset=self.name,
                     label=scene, instance=str(i)) for i in ids]
