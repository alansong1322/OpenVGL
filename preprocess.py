import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

PACKAGE = Path(__file__).resolve().parent


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare a dataset for OpenVGL training."
    )
    parser.add_argument(
        "dataset",
        choices=["scannet", "scannetpp", "dl3dv", "co3dv2", "matrixcity", "omniworld"],
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--source", type=Path, help="Input directory for ScanNet, DL3DV, or MatrixCity"
    )
    parser.add_argument("--scene")
    args = parser.parse_args()
    root = args.data_root.resolve()
    os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    from datasets.snapshot import load_child

    if args.dataset == "omniworld":
        destination = root / "omniworld_game_11k/splits_v1/train_sequences.txt"
        source = PACKAGE / "manifests/preparation/omniworld_train_sequences.txt"
        if destination.exists() and destination.read_bytes() != source.read_bytes():
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    elif args.dataset == "co3dv2":
        child = load_child("CO3DV2", root)
        child._update_index()
        child._update_geometry_index()
    elif args.dataset == "scannet":
        if args.source is None:
            parser.error("--source must contain the official .sens files")
        from preparation.scannet import extract_scene

        child = load_child("ScanNet", root)
        for scene, frames in child.records:
            if args.scene and scene != args.scene:
                continue
            stream = args.source / scene / f"{scene}.sens"
            if not stream.exists():
                stream = args.source / f"{scene}.sens"
            destination = root / "scannet_dense_train" / scene
            if destination.exists():
                raise FileExistsError(destination)
            destination.mkdir(parents=True)
            extract_scene(stream, destination, len(frames))
            print(scene, flush=True)
    elif args.dataset == "scannetpp":
        import renderpy
        import preparation.scannetpp as renderer

        scene_data_root = root / "scannetpp"
        rows = json.loads(
            (PACKAGE / "manifests/preparation/ScanNetPP.json").read_text()
        )
        for row in rows:
            if args.scene and row["scene"] != args.scene:
                continue
            calibration = (
                scene_data_root
                / "data"
                / row["scene"]
                / "dslr/nerfstudio/transforms_undistorted.json"
            )
            if (
                hashlib.sha256(calibration.read_bytes()).hexdigest()
                != row["transforms_sha256"]
            ):
                raise ValueError(
                    "ScanNet++ calibration differs from the original preparation"
                )
            renderer.render_scene(row, renderpy, scene_data_root)
    elif args.dataset == "dl3dv":
        if args.source is None:
            parser.error("--source must contain per-scene official COLMAP binaries")
        from preparation.dl3dv import validate

        child = load_child("DL3DV", root)
        for record in child.records:
            scene = record[0]
            if args.scene and scene != args.scene:
                continue
            source = args.source / scene
            destination = root / "dl3dv_colmap_sparse_v1" / scene
            if (destination / "sparse_depth.h5").exists():
                raise FileExistsError(destination)
            destination.mkdir(parents=True, exist_ok=True)
            for name in ("cameras.bin", "images.bin", "points3D.bin"):
                shutil.copyfile(source / name, destination / name)
            row = {"scene": scene, "camera_json": record[1], "rgb_root": record[2]}
            result = validate(
                destination,
                row,
                {"files": ["cameras.bin", "images.bin", "points3D.bin"]},
            )
            if not result["eligible"]:
                raise ValueError(
                    f"Sparse geometry no longer meets the recorded policy: {scene}"
                )
            write_json(
                root / "dl3dv_reference_checks" / f"{scene.replace('/', '__')}.json",
                result,
            )
            print(scene, flush=True)
    elif args.dataset == "matrixcity":
        if args.source is None:
            parser.error(
                "--source must contain extracted_v1 and raw from the official MatrixCity archives"
            )
        rows = json.loads(
            (PACKAGE / "manifests/preparation/MatrixCity.json").read_text()
        )
        target = root / "matrixcity_small_train"
        for row in rows:
            identity = "/".join(
                (row[k] for k in ("city", "view_type", "split", "trajectory"))
            )
            if args.scene and (not identity.startswith(args.scene)):
                continue
            for key, suffix in [("rgb_dir", ".png"), ("depth_dir", ".exr")]:
                destination = target / row[key]
                destination.mkdir(parents=True, exist_ok=True)
                for stem in row["frames"]:
                    source = args.source / row[key] / (stem + suffix)
                    dest = destination / (stem + suffix)
                    if dest.exists():
                        raise FileExistsError(dest)
                    shutil.copyfile(source, dest)
        for source in (args.source / "raw").rglob("*.json"):
            dest = target / "raw" / source.relative_to(args.source / "raw")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)


if __name__ == "__main__":
    main()
