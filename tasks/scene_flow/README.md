# 3D scene flow

Predict how each pixel in a query frame moves in 3D across a video. Displacements are expressed in the query camera’s coordinate system. The backbone and [4RC](https://github.com/Luo-Yihang/4RC) motion decoder are fine-tuned together.

## Setup

Follow the [installation](../../README.md#setup) and [checkpoint](../../README.md#pre-trained-checkpoint) instructions, then prepare [PointOdyssey](../../data_preparation/pointodyssey/README.md). Run both commands from the repository root.

## Training

```bash
accelerate launch --config_file configs/accelerate/ddp.yaml --num_processes 1 -m tasks.scene_flow.train \
    data_root=/path/to/PointOdyssey \
    backbone_ckpt=weights/pretrained.safetensors \
    name=scene_flow_pointodyssey
```

Checkpoints are saved in `outputs/scene_flow_pointodyssey/ckpts/`. Rerun the same command to resume from the latest checkpoint.

## Evaluation

```bash
python -m tasks.scene_flow.evaluate data_root=/path/to/PointOdyssey \
    ckpt=outputs/scene_flow_pointodyssey/ckpts/checkpoint_54
```

The script evaluates 100 test clips of 128 consecutive frames. The query is frame 0. It scores the central 512 columns at 518 × 336 and converts predictions to meters using the ground-truth scene scale. Table 1 uses the **dynamic points** results. EPE is the mean 3D end-point error in meters. APD averages the percentage of points within 0.1, 0.3, 0.5, and 1.0 meters of the target.

Results are saved to `outputs/scene_flow_pointodyssey/eval_pointodyssey_test_128f.json`.

## Training details

We train on one H100 for 137,500 updates (55 epochs of 2,500). Each clip contains 4–12 frames sampled at intervals of 1–5 frames, with a random query frame. Batches contain at most 12 images. AdamW uses constant learning rates of 5e-5 for the head and 5e-6 for the backbone. Training uses BF16, weight decay of 0.05, and gradient clipping at 1.0. Validation uses 100 short clips after each epoch.

See [`config.yaml`](config.yaml) for the full settings.

## Motion decoder

The [motion decoder](motion_head.py) uses the cross-view features from backbone blocks 19, 27, 33, and 39 (zero-based). The query frame’s patch tokens attend to each target frame’s patches. The target camera token replaces the 4RC time token. A DPT head predicts a 3D displacement and confidence for each pixel.
