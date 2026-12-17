from pathlib import Path
import torch
from safetensors.torch import load_file


def read_weights(path):
    path = Path(path)
    state = (
        load_file(str(path))
        if path.suffix == ".safetensors"
        else torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    )
    for wrapper in ("state_dict", "model", "module"):
        if isinstance(state.get(wrapper), dict):
            state = state[wrapper]
    result = {}
    for key, value in state.items():
        while key.startswith(("module.", "_orig_mod.")):
            key = key.split(".", 1)[1]
        key = key.replace("point_head.", "geometry_head.").replace(
            "backbone.pretrained.", "backbone.transformer."
        )
        result[key] = value
    return result


def load_weights(model, path, backbone_only=False):
    state = read_weights(path)
    if backbone_only:
        state = {
            k: v
            for k, v in state.items()
            if k.startswith("backbone.") or k in ("image_mean", "image_std")
        }
        result = model.load_state_dict(state, strict=False)
        if (
            any(k.startswith("backbone.") for k in result.missing_keys)
            or result.unexpected_keys
        ):
            raise ValueError("The checkpoint does not match the multi-view backbone.")
    else:
        model.load_state_dict(state, strict=True)
