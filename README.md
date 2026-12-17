# OpenVGL · Feature analysis

[3D reconstruction](https://github.com/alansong1322/OpenVGL/tree/main) · [Multi-view pre-training](https://github.com/alansong1322/OpenVGL/tree/pre-training) · [Model weights](https://huggingface.co/open-vgl/OpenVGL)

Evaluate the multi-view pre-trained backbone on the four downstream tasks in Table 1 using the protocols in Appendix A.2. Each task guide includes training and evaluation commands.

| Task | Dataset | Backbone |
| --- | --- | --- |
| [Camera and geometry prediction](tasks/camera_geometry/README.md) | [Matterport3D](data_preparation/matterport3d/README.md) | Fine-tuned |
| [2D flow](tasks/flow2d/README.md) | [StaticThings3D](data_preparation/staticthings3d/README.md) | Fine-tuned |
| [3D scene flow](tasks/scene_flow/README.md) | [PointOdyssey](data_preparation/pointodyssey/README.md) | Fine-tuned |
| [Robot action prediction](tasks/vla/README.md) | [RoboCasa365](data_preparation/robocasa/README.md) | Frozen |

## Setup

```bash
git clone --branch feature-analysis https://github.com/alansong1322/OpenVGL.git OpenVGL-feature-analysis
cd OpenVGL-feature-analysis
```

For robot action prediction, use the [GR00T environment](tasks/vla/README.md#setup). The other three tasks share this environment.

```bash
conda create -n openvgl-feature-analysis python=3.11 -y
conda activate openvgl-feature-analysis
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt huggingface_hub
```

## Pre-trained checkpoint

Prepare the [v1.0.2 checkpoint](https://huggingface.co/open-vgl/OpenVGL/tree/v1.0.2) once. This saves a local copy as `weights/pretrained.safetensors` with the parameter names expected by this branch.

```bash
mkdir -p weights
python - <<'PYTHON'
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file

path = hf_hub_download("open-vgl/OpenVGL", "multiview_pretrained.safetensors", revision="v1.0.2")
state = load_file(path)
state = {k.replace("backbone.transformer.", "backbone.pretrained.", 1): v for k, v in state.items()}
save_file(state, "weights/pretrained.safetensors")
PYTHON
```

Each task loads the backbone from this file. Use the resulting task checkpoint for evaluation.

## License

The original OpenVGL code is released under the [MIT License](LICENSE). All [three model checkpoints](https://huggingface.co/open-vgl/OpenVGL/blob/v1.0.2/LICENSE) are for **noncommercial use only** under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

Third-party components and adaptations retain their own terms, including noncommercial restrictions. See the [third-party notices](https://github.com/alansong1322/OpenVGL/blob/main/licenses/NOTICES.txt), [Pi3 license](licenses/Pi3.txt), and [CC BY-NC-SA 4.0](licenses/CC-BY-NC-SA-4.0.txt).

The task directories include licenses for [UniCeption](tasks/flow2d/uniception/LICENSE_UniCeption), [4RC](tasks/scene_flow/arc/LICENSE_4RC), and [Isaac-GR00T](tasks/vla/Isaac-GR00T/LICENSE).

## Acknowledgements

This code builds on [DINOv2](https://github.com/facebookresearch/dinov2),
[Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), [Pi3](https://github.com/yyfz/Pi3),
[MoGe](https://github.com/microsoft/MoGe), [DUSt3R](https://github.com/naver/dust3r),
[VGGT](https://github.com/facebookresearch/vggt), [4RC](https://github.com/Luo-Yihang/4RC),
[UFM](https://github.com/UniFlowMatch/UFM), [UniCeption](https://github.com/castacks/UniCeption),
[StaticThings3D / robustmvd](https://github.com/lmb-freiburg/robustmvd),
[GR00T](https://github.com/NVIDIA/Isaac-GR00T) and [RoboCasa](https://github.com/robocasa/robocasa).
