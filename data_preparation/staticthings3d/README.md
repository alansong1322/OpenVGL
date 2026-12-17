# StaticThings3D data preparation (2D flow)

StaticThings3D ([Schröppel et al., 3DV 2022](https://github.com/lmb-freiburg/robustmvd)) is a synthetic multi-view
dataset of static FlyingThings3D-style scenes with ground-truth depth and camera poses: 2250 sequences, 10 frames per
sequence for each of two cameras, and two renders per image (`clean` and `final`). We train and evaluate 2D flow on
image pairs. Ground-truth flow and covisibility are computed from depth and poses at load time.

## 1. Download

```bash
bash data_preparation/staticthings3d/download.sh /path/to/staticthings3d
```

This downloads `depths`, `frames_cleanpass`, `frames_finalpass`, `intrinsics` and `poses` from the
[University of Freiburg](https://lmb.informatik.uni-freiburg.de/data/StaticThings3D_3DV22/) and extracts them.

## 2. Preprocess

```bash
python data_preparation/staticthings3d/preprocess.py /path/to/staticthings3d /path/to/StaticThings3D_processed
```

This resizes every image to 533×300 (short side 300). Depth maps are stored as float32 `.exr` and the cameras as one
JSON file per sequence (28 GB in total). The script can be re-run; finished sequences are skipped.

## 3. Pair list

Training and evaluation sample image pairs from DUSt3R's curated StaticThings3D pair list `staticthings_pairs.npy`
(337,500 pairs), available from the [DUSt3R repository](https://github.com/naver/dust3r#datasets). This is a structured array with fields `(scene, seq, cam1, im1, cam2, im2)`, e.g.
`(b'A', 222, b'l', 12, b'r', 15)`. Put it at `/path/to/StaticThings3D_processed/staticthings_pairs.npy`, or pass
`pairs_path=`.

## Layout

```
/path/to/StaticThings3D_processed/
  annotations/TRAIN_<A|B|C>_<NNNN>.json     image_names; per image: image_size_wh, R, T (OpenCV world -> camera),
                                            focal_length, principal_point (pixels)
  images/TRAIN_<A|B|C>_<NNNN>/<FFFF>_<left|right>_<clean|final>.jpg
  depths/TRAIN_<A|B|C>_<NNNN>/<FFFF>_<left|right>.exr
  staticthings_pairs.npy
```

Pass `data_root=/path/to/StaticThings3D_processed` to `tasks.flow2d.train` and `tasks.flow2d.evaluate`. On startup the
training script prints `split=train: 2205 sequences` and `split=val: 45 sequences`. There is no official split, so 2%
of the sequences are held out with a fixed seed.
