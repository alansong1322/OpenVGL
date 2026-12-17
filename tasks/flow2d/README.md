# 2D flow

Predict pixel displacement and covisibility in both directions between two views of a static scene. The backbone and [UFM](https://github.com/UniFlowMatch/UFM) decoder are fine-tuned together.

## Setup

Follow the [installation](../../README.md#setup) and [checkpoint](../../README.md#pre-trained-checkpoint) instructions, then prepare [StaticThings3D](../../data_preparation/staticthings3d/README.md). Run both commands from the repository root.

## Training

```bash
accelerate launch --config_file configs/accelerate/ddp.yaml --num_processes 2 -m tasks.flow2d.train \
    data_root=/path/to/StaticThings3D_processed \
    backbone_ckpt=weights/pretrained.safetensors \
    name=flow2d_staticthings3d
```

Checkpoints are saved in `outputs/flow2d_staticthings3d/ckpts/`. Rerun the same command to resume from the latest checkpoint.

## Evaluation

```bash
python -m tasks.flow2d.evaluate data_root=/path/to/StaticThings3D_processed \
    ckpt=outputs/flow2d_staticthings3d/ckpts/checkpoint_47
```

The script scores 1,680 directed pairs across 45 held-out sequences at 518 × 392. Table 1 reports end-point error (EPE) and the fractions of covisible pixels with errors above 1 and 5 pixels. For comparisons across models, check that `data_fingerprint` matches.

Results are saved to `outputs/flow2d_staticthings3d/eval_staticthings3d_val.json`.

## Training details

We train on two H100s for 96,000 updates (48 epochs of 2,000). Each GPU processes six pairs in both directions. AdamW uses peak learning rates of 5e-5 for the decoder and 5e-6 for the backbone, with 4.8 epochs of linear warmup followed by cosine decay to 1% of the peak. Training uses BF16 with FP32 heads, weight decay of 0.05, and gradient clipping at 1.0. Validation uses the held-out sequences after each epoch.

See [`config.yaml`](config.yaml) for the full settings.

## Model and supervision

The [model](model.py) encodes the two views once. A 12-layer transformer mixes the patch tokens from both views. Two DPT heads predict flow and covisibility. The decoder components come from [UniCeption](uniception/LICENSE_UniCeption).

[Ground-truth flow](flow_gt.py) is computed on the GPU from depth and camera poses. A source pixel is covisible if projecting it into the other view and back returns it within 5 pixels of its original position. The loss combines a robust regression loss on covisible pixels with a binary cross-entropy loss on known covisibility labels.
