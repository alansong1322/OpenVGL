# PointOdyssey data preparation (3D scene flow)

We use the official [PointOdyssey](https://pointodyssey.com/) release from Hugging Face
([aharley/pointodyssey](https://huggingface.co/datasets/aharley/pointodyssey)). Only the `train` and `test` splits are needed
(~130 GB and ~25 GB after extraction).

```bash
bash data_preparation/pointodyssey/download.sh /path/to/PointOdyssey
```

The expected layout is:

```
/path/to/PointOdyssey/
  train/<sequence>/
    anno.npz              intrinsics, extrinsics (world -> camera), trajs_3d, visibs, valids
    rgbs/rgb_%05d.jpg
    depths/depth_%05d.png  uint16, depth = value / 65535 * 1000 m
  test/<sequence>/...
```

Pass `data_root=/path/to/PointOdyssey` to `tasks.scene_flow.train` and `tasks.scene_flow.evaluate`.
Sequences whose `trajs_3d` is a placeholder, or with fewer than 24 frames, are skipped automatically.
