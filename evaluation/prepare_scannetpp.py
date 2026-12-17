"""Build the evaluation layout from the official ScanNet++ DSLR files and meshes."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from preparation.scannetpp import FAR, NEAR, scaled_camera, world_to_camera

MANIFEST = Path(__file__).resolve().parents[1] / "manifests/evaluation/scannetpp.json"
SIZE = (450, 300)


def prepare_scene(source, destination, name, selection):
    root = source / "data" / name
    dslr = root / "dslr"
    metadata = json.loads((dslr / "nerfstudio/transforms_undistorted.json").read_text())
    frames = {
        Path(row["file_path"]).name: row
        for key in ("frames", "test_frames")
        for row in metadata.get(key, [])
    }
    target = destination / name / "dslr_undistort"
    images = target / "images"
    images.mkdir(parents=True, exist_ok=True)
    if selection["dense"]:
        import renderpy

        depths = target / "depths"
        depths.mkdir(exist_ok=True)
        renderer = renderpy.Render()
        renderer.setupMesh(str(root / "scans/mesh_aligned_0.05.ply"))

    extrinsics = []
    for filename in selection["frames"]:
        frame = frames[filename]
        with Image.open(dslr / "resized_undistorted_images" / filename) as image:
            rgb = image.convert("RGB").resize(SIZE, Image.Resampling.LANCZOS)
            rgb.save(images / filename, quality=95)
        w2c = world_to_camera(frame["transform_matrix"])
        # Invert the camera convention conversion used by read_scene.
        camera = np.diag([-1.0, -1.0, 1.0]) @ w2c[:3]
        extrinsics.append(
            dict(
                image_name=filename, R=camera[:, :3].T.tolist(), T=camera[:, 3].tolist()
            )
        )
        if selection["dense"]:
            k = scaled_camera({**metadata, **frame}, *SIZE)
            renderer.setupCamera(
                k["height"],
                k["width"],
                k["fx"],
                k["fy"],
                k["cx"],
                k["cy"],
                "PINHOLE",
                np.empty(0, np.float64),
            )
            _, depth, _ = renderer.renderAll(w2c, NEAR, FAR)
            mm = np.rint(np.clip(np.asarray(depth) * 1000.0, 0, 65535)).astype(
                np.uint16
            )
            Image.fromarray(mm).save(depths / (Path(filename).stem + ".png"))
    (target / "cameras.json").write_text(
        json.dumps({"extrinsics": extrinsics}, indent=2) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-root", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="New processed data directory"
    )
    parser.add_argument("--scene", help="Prepare one scene ID")
    args = parser.parse_args()
    scenes = json.loads(MANIFEST.read_text())
    if args.scene:
        scenes = {args.scene: scenes[args.scene]}
    for name, selection in scenes.items():
        prepare_scene(args.official_root, args.output, name, selection)
        print(name, flush=True)


if __name__ == "__main__":
    main()
