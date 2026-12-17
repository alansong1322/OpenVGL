# NVIDIA Isaac GR00T

This copy of GR00T N1.5 uses OpenVGL scene tokens for robot action prediction on RoboCasa365.
Follow the [setup, training and evaluation guide](../README.md) from the root of the `feature-analysis` branch.

## Changes in this copy (OpenVGL release)
This directory is [robocasa-benchmark/Isaac-GR00T](https://github.com/robocasa-benchmark/Isaac-GR00T) at commit `9d7d7a9` (Apache-2.0, see [LICENSE](LICENSE)), modified as follows:
- `gr00t/model/scene_tokens.py` (new): frozen OpenVGL scene encoder, 4x4 patch-token pooling and the projector MLP.
- `gr00t/model/gr00t_n1.py`: optional `scene_cfg` in the config; projected scene tokens are appended to `backbone_features`.
- `gr00t/data/transform/video.py`, `gr00t/model/transforms.py`, `gr00t/experiment/data_config.py`: `VideoStashViews` and the `panda_omron_scene` data config, which pass the un-augmented views to the scene encoder.
- `scripts/gr00t_finetune.py`: `--scene-*` options.
- `gr00t/experiment/trainer.py`: allowlists numpy globals so `--resume` works with numpy 2 / torch 2.5.1.
- `gr00t/utils/video.py` retries transient OpenCV failures and imports Decord only when selected.
- `gr00t/model/policy.py` removes the batch dimension for tensor observations.
- `scripts/get_aggregate_results.py` takes checkpoint directories as arguments.
- Removed: README media, `demo_data/`, `getting_started/`, `deployment_scripts/`, `tests/`, Dockerfiles, CI config and demo scripts not used for RoboCasa training / evaluation.
