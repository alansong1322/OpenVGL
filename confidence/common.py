import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = Path(os.environ["OPENVGL_CONFIDENCE_OUTPUT"]).resolve()
BASE = Path(os.environ["OPENVGL_BASE_CHECKPOINT"]).resolve()
SKY_SOURCE = Path(os.environ["OPENVGL_SKY_MODEL"]).resolve()
ACCUM, WORLD, STEPS, SEED = 10, 8, 5000, 451210


def environment():
    RUN.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        OPENCV_IO_ENABLE_OPENEXR="1",
        OPENVGL_FAIL_FAST_DATA="1",
        OPENVGL_DATA_RECOVERY_LOG=str(RUN / "data_recoveries.jsonl"),
        TOKENIZERS_PARALLELISM="false",
    )


def load_base(device):
    from openvgl import OpenVGL
    from openvgl.checkpoint import load_weights

    model = OpenVGL(**json.loads((ROOT / "configs/model.json").read_text()))
    load_weights(model, BASE)
    return model.requires_grad_(False).eval().to(device)


def recipe():
    return dict(
        base_checkpoint=str(BASE),
        target="depth_intrinsics",
        world_size=WORLD,
        accumulation=ACCUM,
        frames=[2, 24],
        steps=STEPS,
        lr=5e-5,
        warmup=200,
        weight_decay=0.05,
        betas=[0.9, 0.95],
        seed=SEED,
    )
