"""Evaluate OpenVGL on fixed multi-view sequences."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluation.geometry import geometry_metrics, reference_points
from evaluation.omega.metrics import (
    pose_errors,
    pose_metrics,
    depth_metrics,
    resize_depth,
    crop_depth,
)
from evaluation.preprocessing import load_images, reference_depth
from evaluation.datasets import AUXILIARY, read_sequence
from evaluation.summarize import DYNAMIC, STATIC, summarize
from openvgl import OpenVGL

ROOT = Path(__file__).resolve().parent
DATASETS = STATIC + DYNAMIC


def score_depth(prediction, depths, plans):
    scores = []
    for estimate, depth, plan in zip(prediction, depths, plans):
        left, top, right, bottom = plan["crop"]
        width, height = plan["native_wh"]
        crop = (left / width, top / height, right / width, bottom / height)
        gt = crop_depth(reference_depth(depth)[None], crop)
        if (np.isfinite(gt) & (gt > 0.1) & (gt < 100)).sum() < 10:
            continue
        y, x = plan["pad_top_left"]
        h, w = plan["resized_hw"]
        pred = resize_depth(estimate[None, y : y + h, x : x + w], gt.shape[-2:])
        scores.append(depth_metrics(pred, gt))
    if not scores:
        raise ValueError("No frames have sufficient valid reference depth")
    return {
        "AbsRel": float(np.mean([r["AbsRel"] for r in scores])),
        "delta125 (%)": float(100 * np.mean([r["delta125"] for r in scores])),
    }


@torch.inference_mode()
def evaluate_scene(
    model,
    device,
    paths,
    poses,
    depths=None,
    intrinsics=None,
    *,
    camera=True,
):
    images, plans = load_images(paths)
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        output = model(images[None].to(device))
    scores = {}
    rotation = translation = None
    if camera:
        predicted_poses = output["camera_poses"][0].double().cpu().numpy()
        rotation, translation = pose_errors(
            np.linalg.inv(predicted_poses), np.linalg.inv(poses)
        )
        scores.update(pose_metrics(rotation, translation))
    if depths is not None:
        z = output["local_points"][0, ..., 2].float().cpu().numpy()
        scores.update(score_depth(z, depths, plans))
        if intrinsics is not None:
            points = output["points"][0].float().cpu().numpy()
            gt, mask = reference_points(depths, intrinsics, poses, plans)
            scores.update(geometry_metrics(points, gt, mask))
    return scores, rotation, translation


def evaluate_dataset(model, device, dataset, data_root, aux_root, scenes):
    rows, rotations, translations = {}, [], []
    for name, selection in scenes.items():
        scene = read_sequence(dataset, data_root, aux_root, name, selection)
        rows[name], rot, trans = evaluate_scene(
            model, device, *scene, camera=selection.get("camera", True)
        )
        if rot is not None:
            rotations.append(rot)
            translations.append(trans)
    scores = {}
    if rotations:
        scores.update(
            pose_metrics(np.concatenate(rotations), np.concatenate(translations))
        )
    for key in ("AbsRel", "delta125 (%)", "MSE", "F@5% (%)"):
        values = [row[key] for row in rows.values() if key in row]
        if values:
            scores[key] = float(np.mean(values))
    return {"metrics": scores, "scenes": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights",
        type=Path,
        default=ROOT / "weights",
        help="Model checkpoint or directory (defaults to weights/)",
    )
    parser.add_argument("--dataset", choices=("all", *DATASETS), default="scannetpp")
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Dataset directory, or the common parent for --dataset all",
    )
    parser.add_argument(
        "--aux-root",
        "--official-root",
        dest="aux_root",
        type=Path,
        help="Official ScanNet++ root, CO3Dv2 annotations, or DSAC* depth root",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Override the bundled frame selections for one dataset",
    )
    parser.add_argument("--scene", help="Evaluate a single scene in the manifest")
    parser.add_argument(
        "--output", type=Path, help="Results file (defaults to runs/<dataset>.json)"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    full = args.dataset == "all"
    if full and (args.manifest or args.scene or args.aux_root):
        parser.error("--manifest, --scene and --aux-root apply to a single dataset")

    device = torch.device(args.device)
    model = OpenVGL.from_pretrained(args.weights, with_confidence=False).to(device)
    results = {}
    datasets = DATASETS if full else (args.dataset,)
    for dataset in datasets:
        root = args.data_root / dataset if full else args.data_root
        auxiliary = args.aux_root
        if auxiliary is None and dataset in AUXILIARY:
            auxiliary = root.parent / AUXILIARY[dataset]
        manifest = args.manifest or ROOT / "manifests/evaluation" / f"{dataset}.json"
        scenes = json.loads(manifest.read_text())
        if args.scene:
            scenes = {args.scene: scenes[args.scene]}
        print(f"Evaluating {dataset}", flush=True)
        results[dataset] = evaluate_dataset(
            model, device, dataset, root, auxiliary, scenes
        )

    if full:
        metrics = summarize({name: data["metrics"] for name, data in results.items()})
        report = {"metrics": metrics, "datasets": results}
    else:
        report = results[args.dataset]
    output = args.output or Path("runs") / f"{args.dataset}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
