"""Convert the raw StaticThings3D release into the layout read by dataloader/staticthings3d.py.

    python data_preparation/staticthings3d/preprocess.py /path/to/staticthings3d /path/to/StaticThings3D_processed

For every sequence TRAIN/<A|B|C>/<NNNN> (2250 in total) and every frame 0006-0015 of both cameras, the
960x540 renders are resized so that the short side is 300 px (533x300; Lanczos for the images, nearest
for depth) and written as
    images/TRAIN_<S>_<NNNN>/<FFFF>_<cam>_{clean,final}.jpg   (JPEG quality 80)
    depths/TRAIN_<S>_<NNNN>/<FFFF>_<cam>.exr                 (float32 z-depth)
    annotations/TRAIN_<S>_<NNNN>.json                        R, T (OpenCV world -> camera), intrinsics in pixels
Sequences whose annotation already exists are skipped, so the script can be re-run.
"""
import argparse
import json
import os
import os.path as osp
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")   # must be set before cv2 is imported

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from tqdm import tqdm  # noqa: E402

try:
    LANCZOS, BICUBIC = Image.Resampling.LANCZOS, Image.Resampling.BICUBIC
except AttributeError:
    LANCZOS, BICUBIC = Image.LANCZOS, Image.BICUBIC

FRAMES = range(6, 16)
RAW_W, RAW_H = 960, 540


def read_float3(path):
    """Read a `.float3` array of the StaticThings3D release (H x W, or C x H x W)."""
    with open(path, "rb") as f:
        if f.readline().decode("utf-8") != "float\n":
            raise ValueError(f"{path} is not a float3 file")
        dims = [int(f.readline()) for _ in range(int(f.readline()))]
        return np.fromfile(f, np.float32, int(np.prod(dims))).reshape(list(reversed(dims)))


def resize(images, depth, size):
    """Resize images (PIL) and depth jointly so that both sides are >= size, as in DUSt3R's preprocessing."""
    scale = max(np.array(size) / np.array(images[0].size)) + 1e-8
    out = tuple(int(v) for v in np.floor(np.array(images[0].size) * scale))
    images = [im.resize(out, resample=LANCZOS if scale < 1 else BICUBIC) for im in images]
    depth = cv2.resize(depth, out, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    return images, depth


def process_sequence(raw_root, out_root, subset, seq, short_side):
    name = f"TRAIN_{subset}_{seq}"
    anno_path = osp.join(out_root, "annotations", name + ".json")
    if osp.isfile(anno_path):
        return
    rel = osp.join("TRAIN", subset, seq)
    os.makedirs(osp.join(out_root, "images", name), exist_ok=True)
    os.makedirs(osp.join(out_root, "depths", name), exist_ok=True)

    new_w, new_h = int(RAW_W / RAW_H * short_side), short_side
    anno = {"image_names": []}
    for cam in ("left", "right"):
        for num in FRAMES:
            image_name = f"{num:04d}_{cam}"
            K = read_float3(osp.join(raw_root, "intrinsics", rel, f"{num:04d}.float3"))
            w2c = read_float3(osp.join(raw_root, "poses", rel, cam, f"{num:04d}.float3"))
            depth = read_float3(osp.join(raw_root, "depths", rel, cam, f"{num:04d}.float3"))
            clean = Image.open(osp.join(raw_root, "frames_cleanpass", rel, cam, f"{num:04d}.png")).convert("RGB")
            final = Image.open(osp.join(raw_root, "frames_finalpass", rel, cam, f"{num:04d}.png")).convert("RGB")
            assert clean.size == final.size == (RAW_W, RAW_H), f"unexpected image size in {rel}"

            sx, sy = new_w / RAW_W, new_h / RAW_H
            anno["image_names"].append(image_name)
            anno[image_name] = dict(
                image_size_wh=[new_w, new_h],
                R=w2c[:3, :3].tolist(),                  # OpenCV world -> camera, as released
                T=w2c[:3, 3].tolist(),
                focal_length=[float(K[0, 0]) * sx, float(K[1, 1]) * sy],
                principal_point=[float(K[0, 2]) * sx, float(K[1, 2]) * sy],
            )

            (clean, final), depth = resize([clean, final], depth, (new_w, new_h))
            clean.save(osp.join(out_root, "images", name, image_name + "_clean.jpg"), quality=80)
            final.save(osp.join(out_root, "images", name, image_name + "_final.jpg"), quality=80)
            cv2.imwrite(osp.join(out_root, "depths", name, image_name + ".exr"), depth)

    with open(anno_path, "w") as f:
        json.dump(anno, f, indent=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("raw_root", help="raw StaticThings3D (contains depths/ frames_cleanpass/ ... intrinsics/ poses/)")
    parser.add_argument("out_root", help="output directory")
    parser.add_argument("--short_side", type=int, default=300)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    os.makedirs(osp.join(args.out_root, "annotations"), exist_ok=True)
    jobs = [(subset, seq) for subset in "ABC"
            for seq in sorted(os.listdir(osp.join(args.raw_root, "intrinsics", "TRAIN", subset)))]
    print(f"{len(jobs)} sequences")
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(process_sequence, args.raw_root, args.out_root, s, q, args.short_side) for s, q in jobs]
        for fut in tqdm(futures):
            fut.result()


if __name__ == "__main__":
    main()
