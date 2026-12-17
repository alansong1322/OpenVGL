# Evaluation

We evaluate the final 3D model on ten fixed views per sequence. Evaluation uses the predicted point maps directly, without the confidence head or edge filtering.

## Run evaluation

Use Python 3.10 or 3.11 for the pinned Open3D version. Prepare the [datasets](#datasets) and run these commands from the repository root on `main`.

```bash
python -m pip install -r requirements-eval.txt huggingface_hub
hf download open-vgl/OpenVGL openvgl.safetensors --revision v1.0.1 --local-dir weights
python evaluate.py --dataset all --data-root /path/to/eval
```

To evaluate a [3D training checkpoint](../training/README.md#train-openvgl), pass `--weights path/to/pytorch_model.bin`. For a single dataset, point `--data-root` to its folder.

```bash
python evaluate.py --dataset scannetpp --data-root /path/to/eval/scannetpp
```

The full run writes `runs/all.json` with overall, dataset, and sequence scores. Single runs write `runs/<dataset>.json`. To combine nine separate runs, use `python -m evaluation.summarize runs`.

## Datasets

We use ten fixed views from each of 287 sequences. The table shows sequence counts per task. Place all listed folders directly under `/path/to/eval`.

| Dataset | Folder | Static camera | Dynamic camera | Depth | Geometry | Additional folder |
|---|---|---:|---:|---:|---:|---|
| ScanNet++ | [scannetpp](../manifests/evaluation/scannetpp.json) | 50 | – | 34 | 34 | `scannetpp_official` |
| CO3Dv2 | [co3dv2](../manifests/evaluation/co3dv2.json) | 88 | – | – | – | `co3dv2_annotations` |
| 7-Scenes | [sevenscenes](../manifests/evaluation/sevenscenes.json) | 18 | – | 18 | 18 | `sevenscenes_depth` |
| Neural RGB-D | [nrgbd](../manifests/evaluation/nrgbd.json) | 9 | – | 9 | 9 | |
| DTU | [dtu](../manifests/evaluation/dtu.json) | 22 | – | – | – | |
| ETH3D | [eth3d](../manifests/evaluation/eth3d.json) | 13 | – | 13 | – | |
| Bonn | [bonn](../manifests/evaluation/bonn.json) | – | 26 | 26 | 26 | |
| TUM RGB-D | [tum](../manifests/evaluation/tum.json) | – | 9 | 47 | 47 | |
| DyCheck | [dycheck](../manifests/evaluation/dycheck.json) | – | 14 | 14 | – | |

<details>
<summary>Required files by dataset</summary>

Paths are relative to the dataset folder unless they start with an additional folder name. Use `--aux-root` to override that folder for a single dataset.

| Dataset | Files |
|---|---|
| ScanNet++ | `<scene>/dslr_undistort/` with `images/<frame>.JPG`, `cameras.json` and, for scenes marked `dense`, `depths/<frame>.png` in millimeters. Keep calibration in `scannetpp_official/data/<scene>/dslr/nerfstudio/transforms_undistorted.json`. |
| CO3Dv2 | Cropped images at the paths listed in `co3dv2_annotations/<category>_test.jgz` under `filepath`, with camera parameters `R` and `T`. |
| 7-Scenes | `<scene>/seq-XX/frame-######.color.png` and matching `.pose.txt`. DSAC* depths go in `sevenscenes_depth/7scenes_<scene>/train/depth/seqXX_frame-######.pose.depth.tiff`. |
| Neural RGB-D | `<scene>/` with `images/imgN.png`, `depth/depthN.png`, `poses.txt` and `focal.txt`. |
| DTU | `extracted_v1/Rectified/<scan>/` and `extracted_v1/SampleSet/MVS Data/Calibration/cal18/pos_###.txt`. |
| ETH3D | `<scene>/` with `images/dslr_images_undistorted/`, `ground_truth_depth/dslr_images/` and COLMAP text files in `dslr_calibration_jpg/` and `dslr_calibration_undistorted/`. |
| Bonn | `<sequence>/` with `rgb_110/`, `depth_110/` and the full `groundtruth_110.txt`. |
| TUM RGB-D | `<sequence>/` with `rgb.txt`, `depth.txt`, `groundtruth.txt` and the referenced images. |
| DyCheck | `<scene>/` with `rgb/2x/<frame>.png`, `camera/<frame>.json` and `depth/2x/<frame>.npy`. |

For preprocessed ETH3D scenes, the [reader](datasets.py) also accepts `frames.txt`, `cameras.npz` with world-to-camera matrices in `extrinsics`, `images/<filename>` and metric depth in `depths/<stem>.npz` (key `depth`) or `depths/<stem>.npy`.

</details>

<details>
<summary>Prepare ScanNet++ from the official data</summary>

Install the ScanNet++ toolkit’s `renderpy` extension. Each scene needs `dslr/resized_undistorted_images/`, `dslr/nerfstudio/transforms_undistorted.json` and `scans/mesh_aligned_0.05.ply`.

```bash
python -m evaluation.prepare_scannetpp \
  --official-root /path/to/eval/scannetpp_official --output /path/to/eval/scannetpp
```

We used processed DSLR images and registered depth. Re-encoding images and regenerating depth can change the scores.

</details>

## Metrics

We average datasets equally within each task.

| Task | Metrics |
|---|---|
| Static and dynamic cameras, scored separately | AUC@3° and AUC@30° |
| Depth | AbsRel and δ₁.₂₅ |
| Geometry | Radius-normalized MSE and F@5% |
