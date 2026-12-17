# Robot action prediction

Fine-tune [GR00T N1.5-3B](https://huggingface.co/nvidia/GR00T-N1.5-3B) on RoboCasa365 using a frozen OpenVGL backbone. The policy predicts 16 actions at a time.

## Setup

Run these commands from the [repository root](../../README.md#setup). GR00T requires its own environment.

```bash
conda create -n openvgl_vla python=3.11 -y
conda activate openvgl_vla
python -m pip install torch==2.5.1 torchvision==0.20.1

# simulator + benchmark, at the commits we used
git clone https://github.com/ARISE-Initiative/robosuite.git && git -C robosuite checkout 5ce6643f
git clone https://github.com/robocasa/robocasa.git && git -C robocasa checkout a07e365
python -m pip install -e robosuite
python -m pip install -e robocasa

# GR00T, including the scene-token code
python -m pip install -e tasks/vla/Isaac-GR00T
# robocasa pulls in lerobot, which upgrades torch. Neither training nor evaluation needs lerobot.
python -m pip uninstall -y lerobot torchcodec
python -m pip install torch==2.5.1 torchvision==0.20.1 tianshou==0.5.1 diffusers==0.30.2
python -m pip install --no-build-isolation flash-attn==2.7.1.post4
```

[Prepare the OpenVGL checkpoint](../../README.md#pre-trained-checkpoint) and the [RoboCasa365 data](../../data_preparation/robocasa/README.md). Training uses human demonstrations from 300 tasks. Evaluation needs the kitchen assets and the trained policy. GR00T downloads its base weights from Hugging Face on first use.

## Training

```bash
OPENVGL_CKPT="$PWD/weights/pretrained.safetensors" \
    OUTPUT_DIR=outputs/vla/groot_openvgl bash tasks/vla/train.sh
```

The script saves a checkpoint every 20,000 steps and resumes the latest one automatically. Keep the OpenVGL weights available for evaluation. The policy checkpoint stores their path.

## Evaluation

For Table 1, evaluate the 18 seen atomic tasks and 16 seen composite tasks with 50 episodes per task.

```bash
export CKPT=outputs/vla/groot_openvgl/checkpoint-120000
OPENVGL_CKPT="$PWD/weights/pretrained.safetensors" \
    TASK_SET="atomic_seen composite_seen" bash tasks/vla/eval.sh
python tasks/vla/summarize.py --model_path "$CKPT"
```

Read the `atomic_seen` and `composite_seen` success rates separately. The summary lists unrun tasks as missing. Omitting `TASK_SET` also evaluates 16 unseen composite tasks, for 50 tasks in total.

The script saves each result to `$CKPT/evals/pretrain/<task>/stats.json` and skips completed tasks on restart. For parallel evaluation, set `NUM_SHARDS` and give each GPU a different `SHARD_ID` starting at zero.

## Training details

We use one H100, a batch size of 16, and 120,000 updates. AdamW uses a peak learning rate of 3e-5 with 5% warmup and cosine decay, weight decay of 1e-5, and BF16 precision.

OpenVGL processes the left, right, and wrist views jointly at 224 × 224. We pool the patch tokens to a 4 × 4 grid per view and project the resulting 48 tokens into GR00T’s feature space. The projector and action head are trained while OpenVGL and the Eagle vision-language model stay frozen.

See the [changes to Isaac-GR00T](Isaac-GR00T/README.md#changes-in-this-copy-openvgl-release) for implementation details.
