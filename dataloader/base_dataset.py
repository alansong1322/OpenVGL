"""Multi-view dataset base class (adapted from DUSt3R / Pi3).

A subclass implements `_get_views(idx, resolution, rng)` returning a list of views, each a dict with
  img (PIL), depthmap (H, W), camera_pose (4x4 cam2world, OpenCV), camera_intrinsics (3x3),
  dataset, label, instance.
`__getitem__` adds the world point map `pts3d` and `valid_mask`, and converts the image to a tensor.
Indices are tuples (idx, resolution_idx, frame_num) produced by `DynamicBatchSampler`.
"""
import numpy as np
import pandas as pd
import PIL
from omegaconf import OmegaConf

from . import cropping
from .geometry import depthmap_to_absolute_camera_coordinates
from .transforms import ImgToTensor, JitterJpegLossBlurring


class BaseDataset:
    def __init__(
        self,
        seed=2024,
        resolution=None,     # list of (width, height) or int
        aug_crop=False,      # False or int: rescale slightly larger than the target, then crop
        aug_focal=False,     # False or float in [0, 1]: random center crop (focal augmentation)
        z_far=0,             # > 0: depths beyond z_far are invalid
        frame_num=2,
        augment=False,       # photometric augmentation (color jitter, JPEG, blur)
        mode='train',
        shuffle=True,        # shuffle the order of the returned views
    ):
        self.frame_num = frame_num
        self.transform = JitterJpegLossBlurring if augment else ImgToTensor
        self.shuffle = shuffle
        self._rng = np.random.default_rng(seed)
        self._set_resolutions(resolution)
        self.aug_crop = aug_crop
        self.aug_focal = aug_focal
        self.z_far = z_far
        self.mode = mode
        self.dataset_label = 'BaseDataset'

    def convert_attributes(self):
        """Turn python lists / dicts into numpy arrays / pandas Series, which avoids the copy-on-read
        memory growth of dataloader workers (https://github.com/pytorch/pytorch/issues/13246)."""
        for attr_name in dir(self):
            if attr_name.startswith("__") or callable(getattr(self, attr_name)):
                continue
            value = getattr(self, attr_name)
            try:
                if isinstance(value, list):
                    converted = np.array(value)
                    if value == converted.tolist():
                        setattr(self, attr_name, converted)
                elif isinstance(value, dict):
                    converted = pd.Series(value)
                    if value == converted.to_dict():
                        setattr(self, attr_name, converted)
            except Exception:
                pass

    def _set_resolutions(self, resolutions):
        assert resolutions is not None, 'undefined resolution'
        if OmegaConf.is_config(resolutions):
            resolutions = OmegaConf.to_object(resolutions)
        self._resolutions = []
        for resolution in resolutions:
            width, height = (resolution, resolution) if isinstance(resolution, int) else resolution
            assert isinstance(width, int) and isinstance(height, int), f'bad resolution {resolution}'
            self._resolutions.append([width, height])

    def _crop_resize_if_necessary(self, image, depthmap, intrinsics, resolution, rng=None, info=None):
        """Crop around the principal point, rescale with Lanczos, then crop to `resolution`."""
        if not isinstance(image, PIL.Image.Image):
            image = PIL.Image.fromarray(image)

        # largest window centered on the principal point
        W, H = image.size
        cx, cy = intrinsics[:2, 2].round().astype(int)
        min_margin_x = min(cx, W - cx)
        min_margin_y = min(cy, H - cy)
        assert min_margin_x > W / 5, f'Bad principal point in view={info}: {W}x{H}, cx={cx}'
        assert min_margin_y > H / 5, f'Bad principal point in view={info}: {W}x{H}, cy={cy}'
        crop_bbox = (cx - min_margin_x, cy - min_margin_y, cx + min_margin_x, cy + min_margin_y)
        image, depthmap, intrinsics, _, _ = cropping.crop_image_depthmap(image, depthmap, intrinsics, crop_bbox)

        target_resolution = np.array(resolution)
        if self.aug_focal:
            crop_scale = self.aug_focal + (1.0 - self.aug_focal) * np.random.beta(0.5, 0.5)
            image, depthmap, intrinsics, _, _ = cropping.center_crop_image_depthmap(image, depthmap, intrinsics, crop_scale)
        if self.aug_crop > 1:
            target_resolution += rng.integers(0, self.aug_crop)
        image, depthmap, intrinsics, _, _ = cropping.rescale_image_depthmap(image, depthmap, intrinsics, target_resolution)

        # final crop to the exact resolution
        intrinsics2 = cropping.camera_matrix_of_crop(intrinsics, image.size, resolution, offset_factor=0.5)
        crop_bbox = cropping.bbox_from_intrinsics_in_out(intrinsics, intrinsics2, resolution)
        image, depthmap, intrinsics2, _, _ = cropping.crop_image_depthmap(image, depthmap, intrinsics, crop_bbox)
        return image, depthmap, intrinsics2

    def _get_views(self, idx, resolution, rng):
        raise NotImplementedError

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            if len(idx) == 3:
                idx, res_idx, frame_num = idx
                self.frame_num = frame_num
            else:
                idx, res_idx = idx
        else:
            assert len(self._resolutions) == 1
            res_idx = 0
        resolution = self._resolutions[res_idx]

        error = None
        for _ in range(10):
            try:
                views = self._get_views(idx, resolution, self._rng)
                if self.shuffle:
                    self._rng.shuffle(views)
                for v, view in enumerate(views):
                    view['idx'] = (idx, res_idx, v)
                    width, height = view['img'].size
                    view['true_shape'] = np.int32((height, width))
                    assert np.isfinite(view['camera_pose']).all(), 'NaN in camera pose'
                    assert np.isfinite(view['depthmap']).all(), 'NaN in depthmap'
                    view['z_far'] = self.z_far
                    pts3d, valid_mask = depthmap_to_absolute_camera_coordinates(**view)
                    view['pts3d'] = pts3d
                    view['valid_mask'] = valid_mask & np.isfinite(pts3d).all(axis=-1)
                    view['depthmap'][~view['valid_mask']] = 0.0
                    assert view['valid_mask'].sum() > 0
                    view['img'] = self.transform(view['img'])
            except Exception as e:
                views, error = None, e
                print(f"Failed to load {self.dataset_label}-{idx} ({getattr(self, 'this_views_info', '')}): {e}",
                      flush=True)
                # redraw from the seeded rng (never the failing idx itself) so runs stay reproducible
                if len(self) > 1:
                    idx = (idx + 1 + int(self._rng.integers(0, len(self) - 1))) % len(self)
            if views is not None:
                return views
        raise error
