# Matterport3D data preparation

We use the raw Matterport3D v1 release (undistorted pinhole images). Only 5 of its file types are needed.

## 1. Get access

Matterport3D is distributed by its authors under the [Matterport3D Terms of Use](https://kaldir.vc.cit.tum.de/matterport/MP_TOS.pdf).
Fill in the agreement form at <https://niessner.github.io/Matterport/> to receive the official download script `download_mp.py`.
We do not redistribute this script.

## 2. Download

```bash
bash data_preparation/matterport3d/download.sh /path/to/download_mp.py /path/to/matterport3d
```

This downloads the following file types for all 90 scans into `/path/to/matterport3d/v1/scans/<scan>/<type>.zip`:

| file type | used for |
|---|---|
| `undistorted_camera_parameters` | intrinsics and camera-to-world poses |
| `undistorted_color_images` | RGB images |
| `undistorted_depth_images` | depth maps (uint16, 0.25 mm units) |
| `image_overlap_data` | image-to-image overlap graph, used to sample co-visible views |
| `house_segmentations` | panorama-to-region assignment (one training / test sample = one region) |

## 3. Extract

```bash
bash data_preparation/matterport3d/extract.sh /path/to/matterport3d/v1/scans
```

This unzips every archive in place. The zips can be deleted afterwards. The expected layout is:

```
/path/to/matterport3d/v1/scans/
  <scan>/
    undistorted_camera_parameters/<scan>.conf
    undistorted_color_images/<pano>_i<cam>_<yaw>.jpg
    undistorted_depth_images/<pano>_d<cam>_<yaw>.png
    image_overlap_data/<scan>_iiv.txt
    house_segmentations/panorama_to_region.txt
```

Pass `data_root=/path/to/matterport3d/v1/scans` to `tasks.camera_geometry.train` and `tasks.camera_geometry.evaluate`.

Splits follow the official benchmark split (`tasks/benchmark/scenes_{train,val,test}.txt`):
- training uses every scan outside the val and test lists;
- validation after each epoch uses the 11 val scans;
- `tasks.camera_geometry.evaluate` uses the 18 test scans (366 regions with at least 8 images).
