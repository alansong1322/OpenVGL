"""Reconstruct a colored point cloud from RGB images of one scene."""

import argparse
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageOps
import torch

from openvgl.model import OpenVGL
from openvgl.pointcloud import save_ply


def load_images(directory, long_side):
    extensions = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
    files = sorted(
        (
            p
            for p in directory.iterdir()
            if p.is_file() and p.suffix.lower() in extensions
        ),
        key=lambda p: [
            int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", p.name)
        ],
    )
    if len(files) < 2:
        raise ValueError("Provide at least two images of the same scene.")
    with Image.open(files[0]) as image:
        width, height = ImageOps.exif_transpose(image).size
    scale = long_side / max(width, height)
    size = tuple(14 * max(1, round(side * scale / 14)) for side in (width, height))
    frames = []
    for path in files:
        with Image.open(path) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            frames.append(
                np.asarray(ImageOps.fit(rgb, size, method=Image.Resampling.LANCZOS))
            )
    return np.stack(frames)


@torch.inference_mode()
def reconstruct(images, weights, device, confidence_weights=None):
    model = OpenVGL.from_pretrained(weights, confidence_weights=confidence_weights).to(
        device
    )
    tensor = (
        torch.from_numpy(images)
        .permute(0, 3, 1, 2)
        .unsqueeze(0)
        .to(device, torch.float32)
        / 255
    )
    use_bfloat16 = device.type == "cpu" or torch.cuda.is_bf16_supported()
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
        prediction = model(tensor)
    return {
        k: prediction[k][0].cpu().numpy()
        for k in ("depth", "intrinsics", "camera_to_world", "confidence")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "images", type=Path, help="Directory of RGB images of one scene"
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path(__file__).resolve().parent / "weights",
        help="Model checkpoint or directory (defaults to weights/)",
    )
    parser.add_argument(
        "--confidence-weights",
        type=Path,
        help="Defaults to confidence.safetensors next to the model",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("scene.ply"),
        help="Output PLY file (defaults to scene.ply)",
    )
    parser.add_argument(
        "--long-side", type=int, default=518, help="Target resolution in pixels"
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.5,
        help="Minimum point confidence (default 0.5)",
    )
    parser.add_argument(
        "--edge-filter",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Remove points where depth and surface normals both change sharply",
    )
    args = parser.parse_args()
    if not 0 <= args.confidence <= 1:
        parser.error("--confidence must be between 0 and 1")
    if args.long_side < 14:
        parser.error("--long-side must be at least 14")
    images = load_images(args.images, args.long_side)
    prediction = reconstruct(
        images, args.weights, torch.device(args.device), args.confidence_weights
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = save_ply(
        args.output,
        images,
        **prediction,
        threshold=args.confidence,
        filter_edges=args.edge_filter,
    )
    print(f"Saved {count:,} points to {args.output}")


if __name__ == "__main__":
    main()
