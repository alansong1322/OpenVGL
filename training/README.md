# 3D training

## Setup

Run these commands from the repository root on `main`. Training requires eight GPUs. We used H100s, Python 3.10, and CUDA 12.4.

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-train.txt
```

[Prepare the 16 training datasets](../DATA.md) under a common directory.

## Train OpenVGL

Start from the multi-view pre-trained checkpoint. The two phases of 3D training total 60,000 optimizer updates.

1. [Head-only training](../configs/head_only.json) trains the geometry and camera heads for 5,000 updates with the backbone frozen.
2. [End-to-end training](../configs/end_to_end.json) trains the backbone and both heads jointly for 55,000 updates.

Use the same `RUN` directory for both phases so end-to-end training can load the heads and optimizer state.

```bash
hf download open-vgl/OpenVGL multiview_pretrained.safetensors --revision v1.0.1 --local-dir weights

DATA=/path/to/datasets
RUN=runs/openvgl

torchrun --standalone --nproc_per_node=8 train.py \
  --phase head-only --data-root "$DATA" --output "$RUN" \
  --initialization weights/multiview_pretrained.safetensors

torchrun --standalone --nproc_per_node=8 train.py \
  --phase end-to-end --data-root "$DATA" --output "$RUN"
```

Use the final checkpoint for evaluation and confidence training.

```bash
BASE="$RUN/end_to_end/checkpoints/step_055000/pytorch_model.bin"
```

Pass `--weights "$BASE"` to [evaluate this checkpoint](../evaluation/README.md).

## Train the confidence head

For point cloud export, train the head for 5,000 updates on the [confidence split](../manifests/confidence_split.json) with the base model frozen. SegFormer-B0 provides sky masks.

```bash
hf download nvidia/segformer-b0-finetuned-ade-512-512 config.json model.safetensors \
  --revision 489d5cd81a0b59fab9b7ea758d3548ebe99677da --local-dir weights/segformer

torchrun --standalone --nproc_per_node=8 train_confidence.py \
  --data-root "$DATA" --checkpoint "$BASE" \
  --sky-model weights/segformer --output "$RUN/confidence"
```

Export a point cloud with the trained weights.

```bash
python infer.py path/to/images --weights "$BASE" \
  --confidence-weights "$RUN/confidence/checkpoints/step_05000/depth_intrinsics.pt" \
  --output scene.ply
```

## Resume training

Rerun the same command with `--resume`. For 3D training, pass the latest checkpoint directory. For confidence training, pass its `training.pt` file. Omit `--stop-after` to finish the schedule.
