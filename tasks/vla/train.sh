#!/bin/bash
# Fine-tune GR00T N1.5-3B on the RoboCasa365 pretrain_human300 soup with frozen OpenVGL scene tokens.
#
#   OPENVGL_CKPT="$PWD/weights/pretrained.safetensors" OUTPUT_DIR=outputs/vla/groot_openvgl \
#       bash tasks/vla/train.sh
#
# Paper recipe: 1 NVIDIA H100 (80 GB), batch 16, 120k steps, lr 3e-5 (cosine, 5% warmup), weight decay 1e-5,
# VLM frozen, projector + DiT action head trained. The datasets are found through robocasa's
# DATASET_BASE_PATH (see data_preparation/robocasa/README.md). GR00T N1.5 base weights are downloaded
# from HuggingFace (nvidia/GR00T-N1.5-3B) on first use.
#
# Optional: MAX_STEPS, SAVE_STEPS, REPORT_TO
# (tensorboard | wandb; wandb reads its credentials from your own environment), RESUME (auto | true | false).
set -e
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${OPENVGL_CKPT:?set OPENVGL_CKPT to the absolute path of weights/pretrained.safetensors}"
OUTPUT_DIR=${OUTPUT_DIR:-outputs/vla/groot_openvgl}
MAX_STEPS=${MAX_STEPS:-120000}
SAVE_STEPS=${SAVE_STEPS:-20000}
REPORT_TO=${REPORT_TO:-tensorboard}
mkdir -p "$OUTPUT_DIR"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
# repository root holding the openvgl package (scene_tokens.py derives it from its own path otherwise)
export OPENVGL_REPO=${OPENVGL_REPO:-$(cd "$HERE/../.." && pwd)}

# Resume whenever a checkpoint already exists, so a restarted job does not overwrite $OUTPUT_DIR.
RESUME=${RESUME:-auto}
if [ "$RESUME" = "auto" ]; then
  if compgen -G "$OUTPUT_DIR/checkpoint-*" > /dev/null; then RESUME=true; else RESUME=false; fi
fi

python "$HERE/Isaac-GR00T/scripts/gr00t_finetune.py" \
  --output-dir "$OUTPUT_DIR" \
  --dataset-soup pretrain_human300 \
  --data-config panda_omron_scene \
  --scene-backbone openvgl \
  --scene-checkpoint "$OPENVGL_CKPT" \
  --scene-model-name vitg \
  --scene-pool-size 4 \
  --batch-size 16 \
  --num-gpus 1 \
  --max-steps "$MAX_STEPS" \
  --save-steps "$SAVE_STEPS" \
  --report-to "$REPORT_TO" \
  $( [ "$RESUME" = "true" ] && echo --resume )
