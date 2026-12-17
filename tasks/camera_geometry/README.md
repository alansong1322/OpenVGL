# Camera and geometry prediction

Predict camera poses, fields of view, and a local point map for each view. The backbone, MLP camera head, and DPT geometry head are fine-tuned together.

## Setup

Follow the [installation](../../README.md#setup) and [checkpoint](../../README.md#pre-trained-checkpoint) instructions, then prepare [Matterport3D](../../data_preparation/matterport3d/README.md). Run both commands from the repository root.

## Training

```bash
accelerate launch --config_file configs/accelerate/ddp.yaml --num_processes 2 -m tasks.camera_geometry.train \
    data_root=/path/to/matterport3d/v1/scans \
    backbone_ckpt=weights/pretrained.safetensors \
    name=camera_geometry_mp3d
```

Checkpoints are saved in `outputs/camera_geometry_mp3d/ckpts/`. Rerun the same command to resume from the latest checkpoint.

## Evaluation

```bash
python -m tasks.camera_geometry.evaluate data_root=/path/to/matterport3d/v1/scans \
    ckpt=outputs/camera_geometry_mp3d/ckpts/checkpoint_19
```

The test split uses eight fixed views per region. Table 1 reports pose AUC@15°, RTA@15°, and point-map MSE over 366 regions. The script also reports other pose thresholds and Chamfer distance.

Results are saved to `outputs/camera_geometry_mp3d/eval_test_n8.json`.

## Training details

We train on two NVIDIA RTX PRO 6000 Blackwell GPUs for 100,000 updates (20 epochs of 5,000). Each sample has 2–24 views at 224 × 224, with at most 24 images per GPU. AdamW uses a one-cycle cosine schedule with peak learning rates of 5e-5 for the heads and 1e-5 for the backbone. Training uses BF16 and validates on the Matterport3D validation scenes after each epoch.

See [`config.yaml`](config.yaml) for the full settings.
