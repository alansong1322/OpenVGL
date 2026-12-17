import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Train OpenVGL geometry and camera prediction."
    )
    parser.add_argument("--phase", choices=["head-only", "end-to-end"], required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--initialization",
        type=Path,
        help="Multi-view backbone checkpoint for the head-only phase",
    )
    parser.add_argument(
        "--resume", type=Path, help="Checkpoint directory for the current phase"
    )
    parser.add_argument(
        "--stop-after",
        type=int,
        help="Stop at this update without changing the learning-rate schedule",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    phase = args.phase.replace("-", "_")
    config = json.loads((root / "configs" / f"{phase}.json").read_text())
    model_config = json.loads((root / "configs/model.json").read_text())
    if args.stop_after is not None:
        if not 1 <= args.stop_after <= config["schedule_steps"]:
            parser.error(
                "--stop-after must be within the configured learning-rate schedule"
            )
        config["steps"] = args.stop_after
    initialization = args.initialization
    if args.phase == "head-only" and initialization is None and args.resume is None:
        parser.error(
            "Head-only training needs --initialization with the multi-view pretrained weights"
        )
    if args.phase == "end-to-end" and initialization is None:
        initialization = (
            args.output / "head_only/checkpoints/step_005000/pytorch_model.bin"
        )
    if int(os.environ.get("WORLD_SIZE", "1")) != 8:
        parser.error("Launch this training recipe with torchrun --nproc_per_node=8")
    output = args.output.resolve() / phase
    os.environ.update(
        OPENVGL_DATA_ROOT=str(args.data_root.resolve()),
        OPENCV_IO_ENABLE_OPENEXR="1",
        OPENVGL_DATA_RECOVERY_LOG=str(output / "data_recoveries.jsonl"),
        TOKENIZERS_PARALLELISM="false",
    )
    from training.trainer import GeometryTrainer

    GeometryTrainer(
        config, model_config, args.data_root, output, initialization, args.resume
    ).train()


if __name__ == "__main__":
    main()
