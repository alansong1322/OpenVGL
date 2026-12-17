import numpy as np
import torch
from datasets.arkitscenes_geometry import ARKitScenesGeometryDataset
from datasets.scannetpp_geometry import ScanNetPPGeometryDataset
from datasets.base.utils import unified_collate_fn


class CleanRGBMixin:

    def _get_views(self, *args, **kwargs):
        views = super()._get_views(*args, **kwargs)
        for view in views:
            view["teacher_rgb"] = torch.from_numpy(
                np.asarray(view["img"]).copy()
            ).permute(2, 0, 1)
        return views


class ScanNetPPDataset(CleanRGBMixin, ScanNetPPGeometryDataset):
    pass


class ARKitScenesDataset(CleanRGBMixin, ARKitScenesGeometryDataset):
    pass


def collate_views(batch):
    cleaned = [
        [{k: v for (k, v) in view.items() if k != "teacher_rgb"} for view in sample]
        for sample in batch
    ]
    result = unified_collate_fn(cleaned)
    if any(("teacher_rgb" in v for sample in batch for v in sample)):
        for i, view in enumerate(result):
            view["teacher_rgb"] = torch.stack(
                [
                    sample[i].get(
                        "teacher_rgb",
                        torch.zeros_like(sample[i]["img"], dtype=torch.uint8),
                    )
                    for sample in batch
                ]
            )
    return result
