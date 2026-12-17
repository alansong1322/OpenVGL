from datasets.base.easy_dataset import EasyDataset
from openvgl.utils.geometry import depthmap_to_absolute_camera_coordinates
import json
import numpy as np
import os
import PIL
import openvgl.utils.cropping as cropping
import torchvision.transforms as tvf
from omegaconf import OmegaConf
from datasets.base.transforms import *
from datasets.base.utils import view_name


class BaseDataset(EasyDataset):

    def __init__(
        self,
        seed=2024,
        resolution=None,
        aug_crop=False,
        aug_focal=False,
        z_far=0,
        frame_num=2,
        transform=tvf.ToTensor(),
        cache_file=None,
        save_cache=False,
        mode="train",
        cache_name=None,
        max_refetch=3,
        random_sample_thres=0.1,
        shuffle=True,
        use_sparse_depth=False,
    ):
        super().__init__()
        self.frame_num = frame_num
        self.transform = transform
        self.shuffle = shuffle
        self.use_sparse_depth = use_sparse_depth
        self._rng = np.random.default_rng(seed)
        self._set_resolutions(resolution)
        self.aug_crop = aug_crop
        self.aug_focal = aug_focal
        self.z_far = z_far
        self.dataset_label = "BaseDataset"
        self.save_cache = save_cache
        self.cache_loaded = False
        self.cache_name = cache_name
        if cache_file is not None:
            print(f"[BaseDataset] Loading cache from {cache_file}..")
            res = self.load_cache(cache_file)
            if res:
                self.cache_loaded = True
                print("[BaseDataset] Cache is loaded.")
        self.mode = mode
        self.max_refetch = max_refetch
        self.random_sample_thres = random_sample_thres

    def _record_data_recovery(self, *, failed_idx, replacement_idx, resolution, error):
        path = os.environ.get("OPENVGL_DATA_RECOVERY_LOG", "").strip()
        if not path:
            return
        self._data_recovery_count = getattr(self, "_data_recovery_count", 0) + 1
        payload = {
            "schema": "openvgl_data_recovery_v1",
            "pid": os.getpid(),
            "dataset": self.dataset_label,
            "failed_index": int(failed_idx),
            "replacement_index": int(replacement_idx),
            "resolution": [int(value) for value in resolution],
            "frame_count": int(self.frame_num),
            "worker_dataset_recovery_count": self._data_recovery_count,
            "error_type": type(error).__name__,
            "error": repr(error),
            "sample": getattr(self, "this_views_info", None),
        }
        encoded = (json.dumps(payload, sort_keys=True, default=str) + "\n").encode(
            "utf-8"
        )
        try:
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 384)
            try:
                os.write(descriptor, encoded)
            finally:
                os.close(descriptor)
        except OSError as log_error:
            print(
                f"[{self.dataset_label}] Could not write data-recovery log: {log_error!r}",
                flush=True,
            )

    def _set_resolutions(self, resolutions):
        assert resolutions is not None, "undefined resolution"
        if OmegaConf.is_config(resolutions):
            resolutions = OmegaConf.to_object(resolutions)
        self._resolutions = []
        for resolution in resolutions:
            if isinstance(resolution, int):
                width = height = resolution
            else:
                width, height = resolution
            assert isinstance(
                width, int
            ), f"Bad type for width={width!r} type(width)={type(width)!r}, should be int"
            assert isinstance(
                height, int
            ), f"Bad type for height={height!r} type(height)={type(height)!r}, should be int"
            self._resolutions.append([width, height])
        self.num_resoluions = len(self._resolutions)

    def _crop_resize_if_necessary(
        self,
        image,
        depthmap,
        intrinsics,
        resolution,
        rng=None,
        info=None,
        normal=None,
        far_mask=None,
    ):
        if not isinstance(image, PIL.Image.Image):
            image = PIL.Image.fromarray(image)
        W, H = image.size
        cx, cy = intrinsics[:2, 2].round().astype(int)
        min_margin_x = min(cx, W - cx)
        min_margin_y = min(cy, H - cy)
        assert (
            min_margin_x > W / 5
        ), f"Bad principal point in view={info}, image size is {W}x{H}, and cx, cy are {cx}, {cy}"
        assert (
            min_margin_y > H / 5
        ), f"Bad principal point in view={info}, image size is {W}x{H}, and cx, cy are {cx}, {cy}"
        l, t = (cx - min_margin_x, cy - min_margin_y)
        r, b = (cx + min_margin_x, cy + min_margin_y)
        crop_bbox = (l, t, r, b)
        image, depthmap, intrinsics, normal, far_mask = cropping.crop_image_depthmap(
            image, depthmap, intrinsics, crop_bbox, normal=normal
        )
        W, H = image.size
        target_resolution = np.array(resolution)
        if self.aug_focal:
            crop_scale = self.aug_focal + (1.0 - self.aug_focal) * np.random.beta(
                0.5, 0.5
            )
            image, depthmap, intrinsics, normal, far_mask = (
                cropping.center_crop_image_depthmap(
                    image,
                    depthmap,
                    intrinsics,
                    crop_scale,
                    normal=normal,
                    far_mask=far_mask,
                )
            )
        if self.aug_crop > 1:
            target_resolution += rng.integers(0, self.aug_crop)
        image, depthmap, intrinsics, normal, far_mask = cropping.rescale_image_depthmap(
            image,
            depthmap,
            intrinsics,
            target_resolution,
            normal=normal,
            far_mask=far_mask,
        )
        intrinsics2 = cropping.camera_matrix_of_crop(
            intrinsics, image.size, resolution, offset_factor=0.5
        )
        crop_bbox = cropping.bbox_from_intrinsics_in_out(
            intrinsics, intrinsics2, resolution
        )
        image, depthmap, intrinsics2, normal, far_mask = cropping.crop_image_depthmap(
            image, depthmap, intrinsics, crop_bbox, normal=normal, far_mask=far_mask
        )
        other = [x for x in [normal, far_mask] if x is not None]
        return (image, depthmap, intrinsics2, *other)

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            if len(idx) == 3:
                idx, ar_idx, frame_num = idx
                self.frame_num = frame_num
            else:
                idx, ar_idx = idx
        else:
            assert len(self._resolutions) == 1
            ar_idx = 0
        resolution = self._resolutions[ar_idx]
        error = None
        strict_data = os.environ.get("OPENVGL_FAIL_FAST_DATA", "").lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        for _ in range(self.max_refetch):
            try:
                views = self._get_views(idx, resolution, self._rng)
                if self.shuffle:
                    self._rng.shuffle(views)
                for v, view in enumerate(views):
                    assert (
                        "pts3d" not in view
                    ), f"pts3d should not be there, they will be computed afterwards based on intrinsics+depthmap for view {view_name(view)}"
                    view["idx"] = (idx, ar_idx, v)
                    width, height = view["img"].size
                    view["true_shape"] = np.int32((height, width))
                    assert "camera_intrinsics" in view
                    if "camera_pose" not in view:
                        view["camera_pose"] = np.full((4, 4), np.nan, dtype=np.float32)
                    else:
                        assert np.isfinite(
                            view["camera_pose"]
                        ).all(), f"NaN in camera pose for view {view_name(view)}"
                    assert "pts3d" not in view
                    assert "valid_mask" not in view
                    assert np.isfinite(
                        view["depthmap"]
                    ).all(), f"NaN in depthmap for view {view_name(view)}"
                    view["z_far"] = self.z_far
                    has_geometry = bool(view.get("has_geometry", True))
                    view["has_geometry"] = has_geometry
                    view["has_camera_supervision"] = bool(
                        view.get("has_camera_supervision", True)
                    )
                    if has_geometry:
                        pts3d, valid_mask = depthmap_to_absolute_camera_coordinates(
                            **view
                        )
                        valid_mask = valid_mask & np.isfinite(pts3d).all(axis=-1)
                    else:
                        pts3d = np.zeros((*view["depthmap"].shape, 3), dtype=np.float32)
                        valid_mask = np.zeros(view["depthmap"].shape, dtype=bool)
                    view["pts3d"] = pts3d
                    view["valid_mask"] = valid_mask
                    view["depthmap"][~view["valid_mask"]] = 0.0
                    if has_geometry:
                        assert view["valid_mask"].sum() > 0
                    if "normal" not in view:
                        view["normal"] = None
                for view in views:
                    view["img"] = self.transform(view["img"])
            except Exception as e:
                views = None
                failed_idx = int(idx)
                if hasattr(self, "this_views_info"):
                    message = f"Failed to load data from {self.dataset_label}-{idx} ({self.this_views_info}) for error {e!r}."
                else:
                    message = f"Failed to load data from {self.dataset_label}-{idx} for error {e!r}."
                print(message, flush=True)
                if strict_data:
                    raise RuntimeError(message) from e
                if len(self) > 1:
                    offset = int(self._rng.integers(1, len(self)))
                    idx = (failed_idx + offset) % len(self)
                else:
                    idx = failed_idx
                self._record_data_recovery(
                    failed_idx=failed_idx,
                    replacement_idx=idx,
                    resolution=resolution,
                    error=e,
                )
                error = e
            if views is not None:
                error = None
                break
        if views is None:
            raise error
        return views

    def load_cache(self, cache_file):
        try:
            data = np.load(cache_file, allow_pickle=True).item()
            if isinstance(data, dict):
                for key, value in data.items():
                    setattr(self, key, value)
                return True
            else:
                print("Error: The npy file does not contain a dictionary.")
                return False
        except Exception as e:
            print(f"An error occurred while loading the cache: {e}")
            return False

    def _save_cache(self, keys, desc=None):
        if desc is None:
            save_path = f"data/dataset_cache/{self.dataset_label}_cache.npy"
        else:
            save_path = f"data/dataset_cache/{self.dataset_label}_{desc}_cache.npy"
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        save_dict = {}
        for key in keys:
            save_dict[key] = getattr(self, key)
        np.save(save_path, save_dict)
        print(f"Saved cache to {save_path}.", flush=True)
