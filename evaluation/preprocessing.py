"""Map RGB, intrinsics and depth onto the same patch-aligned grid."""

import cv2
import numpy as np
from PIL import Image
import torch


def target_shape(aspect):
    height, width = (518, 518 / aspect) if aspect >= 1 else (518 * aspect, 518)
    return tuple(max(1, round(side / 14)) * 14 for side in (height, width))


def crop_box(width, height):
    if height / width < 0.5:
        cw = min(width, max(1, int(round(height / 0.5))))
        left = (width - cw) // 2
        return [left, 0, left + cw, height]
    if height / width > 2.0:
        ch = min(height, max(1, int(round(width * 2.0))))
        top = (height - ch) // 2
        return [0, top, width, top + ch]
    return [0, 0, width, height]


def windows(paths):
    plans = []
    for path in paths:
        with Image.open(path) as image:
            w, h = image.size
        box = crop_box(w, h)
        cw, ch = box[2] - box[0], box[3] - box[1]
        th, tw = target_shape(ch / cw)
        plans.append(dict(native_wh=[w, h], crop=box, resized_hw=[th, tw]))
    height, width = (max(x["resized_hw"][j] for x in plans) for j in (0, 1))
    for p in plans:
        h, w = p["resized_hw"]
        p["pad_top_left"] = [(height - h) // 2, (width - w) // 2]
        p["output_hw"] = [height, width]
    return plans


def load_images(paths):
    plans = windows(paths)
    images = []
    for path, plan in zip(paths, plans):
        y, x = plan["pad_top_left"]
        h, w = plan["resized_hw"]
        with Image.open(path) as image:
            if image.mode == "RGBA":
                image = Image.alpha_composite(
                    Image.new("RGBA", image.size, "white"), image
                )
            frame = (
                image.convert("RGB")
                .crop(plan["crop"])
                .resize((w, h), Image.Resampling.BICUBIC)
            )
        canvas = np.full((*plan["output_hw"], 3), 255, dtype=np.uint8)
        canvas[y : y + h, x : x + w] = np.asarray(frame)
        images.append(canvas)
    return torch.from_numpy(np.stack(images)).permute(
        0, 3, 1, 2
    ).contiguous().float() / 255, plans


def transform_intrinsics(k, plan):
    """Map integer pixel centers using the PIL half-pixel convention."""
    left, top, right, bottom = plan["crop"]
    h, w = plan["resized_hw"]
    py, px = plan["pad_top_left"]
    sx, sy = w / (right - left), h / (bottom - top)
    affine = np.array(
        [
            [sx, 0, sx * (0.5 - left) - 0.5 + px],
            [0, sy, sy * (0.5 - top) - 0.5 + py],
            [0, 0, 1.0],
        ],
        dtype=np.float64,
    )
    return affine @ np.asarray(k, dtype=np.float64)


def transform_depth(depth, valid, plan):
    w, h = plan["native_wh"]
    assert depth.shape == valid.shape == (h, w)
    th, tw = plan["resized_hw"]
    py, px = plan["pad_top_left"]
    left, top, right, bottom = plan["crop"]
    depth = np.where(valid, depth, 0).astype(np.float32)
    d = np.asarray(
        Image.fromarray(depth)
        .crop((left, top, right, bottom))
        .resize((tw, th), Image.Resampling.NEAREST),
        dtype=np.float32,
    )
    m = (
        np.asarray(
            Image.fromarray(valid.astype(np.uint8))
            .crop((left, top, right, bottom))
            .resize((tw, th), Image.Resampling.NEAREST)
        )
        > 0
    )
    out = np.zeros(plan["output_hw"], dtype=np.float32)
    mask = np.zeros(plan["output_hw"], dtype=bool)
    out[py : py + th, px : px + tw] = d
    mask[py : py + th, px : px + tw] = m & np.isfinite(d) & (d > 0)
    return out, mask


def reference_depth(depth):
    """VGGT-Ω evaluates depth on a 518-pixel-wide grid before cropping."""
    height, width = depth.shape
    out_height = round(height * 518 / width / 14) * 14
    return cv2.resize(depth, (518, out_height), interpolation=cv2.INTER_NEAREST)
