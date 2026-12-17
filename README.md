# OpenVGL · Multi-view pre-training

[3D reconstruction](https://github.com/alansong1322/OpenVGL/tree/main) · [Feature analysis](https://github.com/alansong1322/OpenVGL/tree/feature-analysis) · [Model weights](https://huggingface.co/open-vgl/OpenVGL)

Train a multi-view backbone on RGB sequences using pairwise flow prediction. A frozen [UFM](https://github.com/UniFlowMatch/UFM) teacher provides dense correspondences between views.

[Pre-train from DINOv2](#pre-train-from-dinov2) · [Fine-tune OpenVGL](#fine-tune-openvgl)

## Setup

```bash
git clone --branch pre-training https://github.com/alansong1322/OpenVGL.git OpenVGL-pretraining
cd OpenVGL-pretraining
conda create -n openvgl-pretraining python=3.11 -y
conda activate openvgl-pretraining
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt huggingface_hub
git clone --recursive https://github.com/UniFlowMatch/UFM.git
python -m pip install -e UFM/UniCeption -e UFM
```

Follow the [data preparation guide](data_preparation/README.md) for each dataset. The examples below use eight GPUs and CUDA 12.8.

## Pre-train from DINOv2

Set the dataset paths under `data_roots` in [`configs/multi.yaml`](configs/multi.yaml). Leave unused datasets at `null`. Initialize the backbone with the [DINOv2 ViT-g/14 weights](https://github.com/facebookresearch/dinov2).

```bash
accelerate launch --config_file configs/accelerate/ddp.yaml --num_processes 8 train.py --config-name multi \
    dinov2_ckpt=/path/to/dinov2_vitg14_pretrain.pth \
    name=openvgl_pretrain
```

## Fine-tune OpenVGL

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

Fine-tune on [MVImgNet](data_preparation/README.md#mvimgnet) using the [default configuration](configs/mvimgnet.yaml).

```bash
accelerate launch --config_file configs/accelerate/ddp.yaml --num_processes 8 train.py \
    data_root=/path/to/mvimgnet \
    ckpt=weights/pretrained.safetensors \
    name=openvgl_finetune
```

`ckpt` loads both the backbone and the flow head. To train a new flow head, replace `ckpt` with `backbone_ckpt`.

Both examples save checkpoints in `outputs/<name>/ckpts/`. Reusing a run name resumes its latest checkpoint. Choose a new name to start a separate run.

## License

The original OpenVGL code is released under the [MIT License](LICENSE). All [three model checkpoints](https://huggingface.co/open-vgl/OpenVGL/blob/v1.0.2/LICENSE) are for **noncommercial use only** under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

Third-party components and adaptations retain their own terms. See the [third-party notices](https://github.com/alansong1322/OpenVGL/blob/main/licenses/NOTICES.txt), [Apache License 2.0](licenses/Apache-2.0.txt), and [Pi3 license](licenses/Pi3.txt).

## Acknowledgements

This code builds on [DINOv2](https://github.com/facebookresearch/dinov2),
[Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), [UFM](https://github.com/UniFlowMatch/UFM),
[Pi3](https://github.com/yyfz/Pi3), [DUSt3R](https://github.com/naver/dust3r) and
[VGGT](https://github.com/facebookresearch/vggt).
