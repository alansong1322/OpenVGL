#!/bin/bash
# Evaluate a trained checkpoint on the RoboCasa365 multi-task benchmark: 50 target tasks
# (18 atomic_seen, 16 composite_seen, 16 composite_unseen), pretrain split, 50 episodes per task,
# 5 parallel envs, 4 denoising steps, 16 action steps per policy call.
#
# For the 34 seen tasks in Table 1, run
#   CKPT=outputs/vla/groot_openvgl/checkpoint-120000 TASK_SET="atomic_seen composite_seen" \
#   OPENVGL_CKPT="$PWD/weights/pretrained.safetensors" \
#       bash tasks/vla/eval.sh
#
# The selected tasks are split into NUM_SHARDS groups balanced by episode horizon, and this
# script runs shard SHARD_ID (default: all tasks in one process). Run the shards as parallel jobs,
# one GPU each, e.g. SHARD_ID=$SLURM_ARRAY_TASK_ID NUM_SHARDS=12. Results go to
# $CKPT/evals/pretrain/<task>/stats.json; a task that already has one is skipped, so a rerun resumes.
# Summarize with:  python tasks/vla/summarize.py --model_path $CKPT
set -e
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${CKPT:?set CKPT to a GR00T checkpoint directory (./checkpoint-120000)}"
NUM_SHARDS=${NUM_SHARDS:-1}
SHARD_ID=${SHARD_ID:-0}
PORT=${PORT:-$((5555 + SHARD_ID))}
TASK_SET=${TASK_SET:-"atomic_seen composite_seen composite_unseen"}

export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export OPENVGL_REPO=${OPENVGL_REPO:-$(cd "$HERE/../.." && pwd)}
# OPENVGL_CKPT (if set) overrides the backbone path stored in $CKPT/config.json.

# $TASK_SET is deliberately unquoted: --task_set takes the group names as separate arguments.
python "$HERE/eval_shard.py" \
  --model_path "$CKPT" \
  --task_set $TASK_SET \
  --split pretrain \
  --n_episodes 50 \
  --n_envs 5 \
  --denoising_steps 4 \
  --n_action_steps 16 \
  --no_video \
  --port "$PORT" \
  --num_shards "$NUM_SHARDS" \
  --shard_id "$SHARD_ID"
