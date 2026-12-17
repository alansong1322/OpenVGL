# Training data

Install the [training dependencies](training/README.md#setup) and choose a common data directory.

```bash
DATA=/path/to/datasets
```

Use the linked sequence lists to download the official data. The commands below create the ScanNet and MatrixCity directories.

| Dataset | Sequences | Directory under `$DATA` |
|---|---:|---|
| [Omniworld](manifests/sequences/Omniworld.json) | 10,187 | `omniworld_game_11k/extracted_v1` |
| [Hypersim](manifests/sequences/Hypersim.json) | 613 | `hypersim/scenes` |
| [Virtual KITTI 2](manifests/sequences/VirtualKitti.json) | 80 | `virtual_kitti_2/extracted` |
| [TartanAir V2](manifests/sequences/TartanAirV2.json) | 1,003 | `tartanair_v2/extracted` |
| [Syn4D](manifests/sequences/Syn4D.json) | 4,039 | `syn4d/extracted_v1` |
| [MegaSynth](manifests/sequences/MegaSynth.json) | 15,099 | `megasynth/extracted_v1` |
| [Dynamic Replica](manifests/sequences/DynamicReplica.json) | 966 | `dynamic_replica/data` |
| [EDEN](manifests/sequences/EDEN.json) | 659 | `eden/extracted` |
| [MVS-Synth](manifests/sequences/MVS-Synth.json) | 106 | `mvs_synth/extracted_v1/GTAV_720` |
| [TartanGround](manifests/sequences/TartanGround.json) | 377 | `tartanground/extracted_v1` |
| [ScanNet++](manifests/sequences/ScanNetPP.json) | 856 | `scannetpp` |
| [DL3DV](manifests/sequences/DL3DV.json) | 7,464 | `dl3dv_10k_480p` |
| [CO3Dv2](manifests/sequences/CO3DV2.json) | 3,496 | `co3dv2_camera` |
| [ARKitScenes](manifests/sequences/ARKitScenes.json) | 4,489 | `arkitscenes_3dod_geometry` |
| [ScanNet](manifests/sequences/ScanNet.json) | 446 | `scannet_dense_train` |
| [MatrixCity](manifests/sequences/MatrixCity.json) | 260 | `matrixcity_small_train` |
| **Total** | **50,140** | |

We use camera and geometry supervision on 14 datasets. DL3DV and CO3Dv2 provide camera supervision and 3D points for scale alignment. See [sampling probabilities](manifests/mixture.json).

## Prepare the files

Preserve the original folder structure when extracting archives.

- **Hypersim** uses `metadata_images_split_scene_v1.csv` and `metadata_camera_parameters.csv` in `hypersim/metadata/`.
- **Dynamic Replica** uses `dynamic_replica/data/train/frame_annotations_train.jgz`.
- **ARKitScenes** uses the 3DOD low-resolution RGB, depth, intrinsics, and trajectory files for each capture.

### Omniworld

Keep the split camera files and `split_info.json`. Save `omniworld_game_metadata.csv` under `omniworld_game_11k/raw_hf/metadata/`.

```bash
python preprocess.py omniworld --data-root "$DATA"
```

### ScanNet and ScanNet++

Extract ScanNet frames from the `.sens` files.

```bash
python preprocess.py scannet --data-root "$DATA" --source /path/to/scannet_sens
```

For ScanNet++, keep the undistorted images, masks, and calibration in `scannetpp/data/<scene>/dslr/` and the aligned mesh in `scans/`. Install the ScanNet++ toolkit’s `renderpy` extension to generate depth maps.

```bash
python preprocess.py scannetpp --data-root "$DATA"
```

### DL3DV and CO3Dv2

Place DL3DV images and `transforms.json` in `dl3dv_10k_480p/<group>/<scene>/`. Keep `cameras.bin`, `images.bin`, and `points3D.bin` in the matching `<group>/<scene>/` folder under the COLMAP source.

For CO3Dv2, keep each category’s `frame_annotations.jgz`, images, depth maps, and depth masks under `co3dv2_camera/<category>/`.

```bash
python preprocess.py dl3dv --data-root "$DATA" --source /path/to/colmap_scenes
python preprocess.py co3dv2 --data-root "$DATA"
```

### MatrixCity

The source directory should contain `extracted_v1/` with the city and trajectory folders and `raw/` with the camera files.

```bash
python preprocess.py matrixcity --data-root "$DATA" --source /path/to/extracted_matrixcity
```

## Build training metadata

```bash
python prepare_data.py --data-root "$DATA"
```

This creates `$DATA/.openvgl_metadata/`. Add `--sample` to load two views per dataset before [starting 3D training](training/README.md#train-openvgl).
