#!/bin/bash
# Download the RoboCasa365 data used by tasks/vla with robocasa's own download scripts.
#
#   bash data_preparation/robocasa/download.sh assets                       # kitchen assets (~23 GB), needed for eval
#   bash data_preparation/robocasa/download.sh datasets /path/to/robocasa   # pretrain_human300 (~106 GB), needed for training
#
# Run inside the conda env that has robocasa installed (see tasks/vla/README.md). Both steps can be
# rerun after an interruption: assets ask before overwriting (answered "y"), datasets skip every
# task whose lerobot/ directory already exists. NPAR parallel downloads (default 6).
set -e
STEP=$1
ROBOCASA_PKG=$(python -c "import robocasa, os; print(os.path.dirname(robocasa.__file__))")

# robocasa reads DATASET_BASE_PATH from robocasa/macros_private.py
if [ ! -f "$ROBOCASA_PKG/macros_private.py" ]; then
  python "$ROBOCASA_PKG/scripts/setup_macros.py"
fi

case "$STEP" in
  assets)
    yes y | python -m robocasa.scripts.download_kitchen_assets
    du -sh "$ROBOCASA_PKG/models/assets"
    ;;
  datasets)
    DATA_ROOT=$2
    [ -n "$DATA_ROOT" ] || { echo "usage: $0 datasets /path/to/robocasa"; exit 1; }
    mkdir -p "$DATA_ROOT"
    DATA_ROOT=$(cd "$DATA_ROOT" && pwd)
    sed -i "s#^DATASET_BASE_PATH *=.*#DATASET_BASE_PATH = \"$DATA_ROOT\"#" "$ROBOCASA_PKG/macros_private.py"
    grep -n "^DATASET_BASE_PATH" "$ROBOCASA_PKG/macros_private.py"
    # the 300 pretraining tasks of the pretrain_human300 soup, one download per task
    python -c "from robocasa.utils.dataset_registry import TASK_SET_REGISTRY; print('\n'.join(TASK_SET_REGISTRY['pretrain300']))" \
      2>/dev/null | grep -v WARNING > "$DATA_ROOT/pretrain300_tasks.txt"
    echo "tasks: $(wc -l < "$DATA_ROOT/pretrain300_tasks.txt")"
    xargs -P "${NPAR:-6}" -I{} sh -c \
      "yes y | python -m robocasa.scripts.download_datasets --tasks {} --split pretrain --source human > /dev/null 2>&1 || echo FAILED {}" \
      < "$DATA_ROOT/pretrain300_tasks.txt"
    echo "downloaded: $(find "$DATA_ROOT/v1.0/pretrain" -maxdepth 4 -name lerobot -type d | wc -l) / 300"
    du -sh "$DATA_ROOT/v1.0"
    ;;
  *)
    echo "usage: $0 assets | datasets /path/to/robocasa"; exit 1 ;;
esac
