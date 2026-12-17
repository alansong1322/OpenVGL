# RoboCasa365 data preparation

The robot action prediction task (`tasks/vla`) uses two parts of [RoboCasa365](https://github.com/robocasa/robocasa).
Both are downloaded with robocasa's own scripts:

| data | size | needed for |
|---|---|---|
| kitchen assets (fixtures, objects, textures) | ~23 GB | training and evaluation (simulation) |
| `pretrain_human300` LeRobot datasets (human demos of the 300 pretraining tasks) | ~106 GB | training only |

Evaluation needs only the kitchen assets.

Install robosuite and robocasa first (see [tasks/vla/README.md](../../tasks/vla/README.md)), then run the commands below
in that env.

## 1. Kitchen assets

```bash
bash data_preparation/robocasa/download.sh assets
```

This creates `robocasa/macros_private.py` (`python robocasa/scripts/setup_macros.py`) if it does not exist. It then runs
`python -m robocasa.scripts.download_kitchen_assets`, which unpacks the assets into the installed package
(`robocasa/models/assets`).

## 2. `pretrain_human300` datasets

```bash
bash data_preparation/robocasa/download.sh datasets /path/to/robocasa_data
```

This sets `DATASET_BASE_PATH = "/path/to/robocasa_data"` in `robocasa/macros_private.py`. Training finds the datasets
through this setting. The script then calls `python -m robocasa.scripts.download_datasets --tasks <task> --split pretrain --source human`
for each of the 300 tasks in robocasa's `pretrain300` task set, 6 downloads at a time (`NPAR=6`). Tasks that already
have a `lerobot/` directory are skipped, so the script can be rerun after an interruption. The result looks like this:

```
/path/to/robocasa_data/v1.0/pretrain/
  atomic/<Task>/<date>/lerobot/      meta/, data/, videos/, extras/   (LeRobot format)
  composite/<Task>/<date>/lerobot/
```

The `pretrain_human300` soup in `robocasa.utils.dataset_registry` lists exactly these 300 directories.
`gr00t_finetune.py --dataset-soup pretrain_human300` loads them as a weighted mixture.
