import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Train confidence prediction with the geometry model frozen."
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Frozen OpenVGL checkpoint"
    )
    parser.add_argument(
        "--sky-model", type=Path, required=True, help="Local SegFormer-B0 directory"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--resume", type=Path, help="Path to training.pt in a confidence checkpoint"
    )
    parser.add_argument(
        "--stop-after", type=int, help="Stop at this update on the original 5K schedule"
    )
    args = parser.parse_args()
    if int(os.environ.get("WORLD_SIZE", "1")) != 8:
        parser.error("Launch with torchrun --nproc_per_node=8")
    os.environ.update(
        OPENVGL_DATA_ROOT=str(args.data_root.resolve()),
        OPENVGL_BASE_CHECKPOINT=str(args.checkpoint.resolve()),
        OPENVGL_SKY_MODEL=str(args.sky_model.resolve()),
        OPENVGL_CONFIDENCE_OUTPUT=str(args.output.resolve()),
    )
    from confidence.train import train

    train(args.resume, args.stop_after)


if __name__ == "__main__":
    main()
