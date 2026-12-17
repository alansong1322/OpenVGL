# Data preparation

Pre-training only needs RGB frames. Each dataset is prepared as folders of frames, one folder per sequence.
Set the folder of each dataset you have under `data_roots` in `configs/multi.yaml`.

## MVImgNet

Fill in the access form of the official [MVImgNet](https://github.com/GAP-LAB-CUHK-SZ/MVImgNet) release to get
the download link. The release is 29 archives, `mvi_00.zip` to `mvi_28.zip`, about 2.3 TB in total. Extract them:

```bash
for z in mvi_*.zip; do unzip -q -n "$z" -d /path/to/mvimgnet; done
```

```
/path/to/mvimgnet/
  <category>/<sequence>/images/*.jpg
```

## RealEstate10K

Download the preprocessed RealEstate10K chunks of [pixelSplat](https://github.com/dcharatan/pixelsplat#acquiring-datasets),
then convert them to images and per-sequence metadata with `process_data.py` of
[LVSM](https://github.com/Haian-Jin/LVSM#1-preparation):

```bash
python process_data.py --base_path /path/to/re10k_chunks --output_dir /path/to/re10k --mode train
```

```
/path/to/re10k/
  train/
    full_list.txt                  one metadata path per line
    metadata/<sequence>.json       {"frames": [{"image_path": ...}, ...]}
    images/<sequence>/*.png
```

## DL3DV

Request access to [DL3DV-ALL-960P](https://huggingface.co/datasets/DL3DV/DL3DV-ALL-960P) and download the images
of every subset (`1K` to `11K`) with the script of the [official repository](https://github.com/DL3DV-10K/Dataset):

```bash
python scripts/download.py --odir /path/to/dl3dv --subset 1K --resolution 960P --file_type images+poses --clean_cache
```

```
/path/to/dl3dv/
  <1K|2K|...|11K>/<sequence>/images_4/frame_*.png
```

## SpatialVID

Download the videos of [SpatialVID-HQ](https://huggingface.co/datasets/SpatialVerse/SpatialVID-HQ)
(see the [official repository](https://github.com/NJU-3DV/SpatialVID)) and extract the frames of every clip to
`<clip id>/img/`:

```
/path/to/spatialvid/
  <clip id>/img/frame_*.jpg
```

We train on the clips listed in [spatialvid_sequences_hq.txt](spatialvid_sequences_hq.txt) (365,362 clip ids, one
per line). The file is part of this repository and is used by default (`datasets.spatialvid.sequence_list`), so
only these clips have to be extracted.

## Waymo

Download the perception dataset of the [Waymo Open Dataset](https://waymo.com/open/download/) and extract the
camera images of every segment. Every (segment, camera) pair is used as one sequence:

```
/path/to/waymo/
  images/<segment>/<frame>_<camera>.jpg      <frame>: integer frame index, <camera>: camera id
```

## EPIC-KITCHENS

Download the RGB frames of EPIC-KITCHENS-100 with the
[official download scripts](https://github.com/epic-kitchens/epic-kitchens-download-scripts) and extract the
archive of every video to its own folder:

```bash
python epic_downloader.py --rgb-frames --output-path /path/to/download
```

```
/path/to/epickitchens/
  <participant>/<video>/frame_*.jpg          e.g. P01/P01_01/frame_0000000001.jpg
```

## DROID

Download [DROID](https://droid-dataset.github.io/droid/the-droid-dataset) and extract every camera video of
every episode to one folder of frames:

```
/path/to/droid/
  <sequence>/frame_%05d.jpg
```

## AerialMegaDepth

Request access to [kvuong2711/aerialmegadepth](https://huggingface.co/datasets/kvuong2711/aerialmegadepth), then
download the data and the precomputed pairs and preprocess them with the scripts of the
[official repository](https://github.com/kvuong2711/aerial-megadepth/tree/main/data_generation):

```bash
hf auth login
python download_data_hf.py --repo_id kvuong2711/aerialmegadepth --local_dir /path/to/aerialmegadepth_raw --allow_patterns "**.zip" --unzip --remove_zip
python download_data.py --output_path ./ --gdrive_link "https://drive.google.com/open?id=19mGncey98Ci4lWuvl3BZ2_7I7_eKV6MS" --unzip --remove_zip
python datasets_preprocess/preprocess_aerialmegadepth.py --megadepth_aerial_dir /path/to/aerialmegadepth_raw \
    --precomputed_pairs ./data_splits/aerial_megadepth_train_part1.npz --output_dir /path/to/aerialmegadepth
cp ./data_splits/aerial_megadepth_train_part1.npz /path/to/aerialmegadepth/
```

```
/path/to/aerialmegadepth/
  aerial_megadepth_train_part1.npz           pairs of co-visible images, used to draw the views of a sample
  <scene>/<image>.jpg                        e.g. <scene> = 0001
```

## TartanAir V2

Download the RGB images of the front left camera of every environment with the
[tartanair](https://tartanair.org/) package (`pip install tartanair`):

```python
import tartanair as ta

ta.init("/path/to/tartanair")
envs = ta.get_all_data()["env"]
ta.download(env=envs, difficulty=["easy", "hard"], modality=["image"], camera_name=["lcam_front"], unzip=True)
```

```
/path/to/tartanair/
  <environment>/Data_<easy|hard>/<P###>/image_lcam_front/*.png
```

## Panda-70M

Download the csv of a training split from the [official repository](https://github.com/snap-research/Panda-70M)
and download the clips with its `video2dataset`:

```bash
git clone https://github.com/snap-research/Panda-70M.git
cd Panda-70M/dataset_dataloading/video2dataset && pip install -e . && cd ..
video2dataset --url_list="<csv_file>" --url_col="url" --caption_col="caption" --clip_col="timestamp" \
              --output_folder="/path/to/panda70m_videos" \
              --save_additional_columns="[matching_score,desirable_filtering,shot_boundary_detection]" \
              --config="video2dataset/video2dataset/configs/panda70m.yaml"
```

This gives `<shard>/<clip>.mp4`. Extract the frames of every clip to a folder with the name of the clip:

```
/path/to/panda70m/
  <shard>/<clip>/frame_*.jpg                 e.g. 00000/0000000_00000/frame_000001.jpg
```

## Ego4D

Accept the [license agreement](https://ego4d-data.org/docs/start-here/) to get the AWS credentials, then download
the videos with the official CLI and extract the frames of every video to a folder with its uid:

```bash
pip install ego4d
ego4d --output_directory=/path/to/ego4d_download --datasets video_540ss
```

```
/path/to/ego4d/
  <video uid>/frame_*.jpg
```

## EgoDex

Download and unzip the training archives (`part1.zip` to `part5.zip`) of
[EgoDex](https://github.com/apple/ml-egodex):

```bash
for i in 1 2 3 4 5; do
    curl "https://ml-site.cdn-apple.com/datasets/egodex/part$i.zip" -o part$i.zip && unzip part$i.zip
done
```

This gives `part<i>/<task>/<episode>.mp4`. Extract the frames of every episode to a folder with the same name:

```
/path/to/egodex/
  part<i>/<task>/<episode>/frame_*.jpg       e.g. part1/<task>/0/frame_000001.jpg
```

## Egocentric-10K

Accept the conditions of [builddotai/Egocentric-10K](https://huggingface.co/datasets/builddotai/Egocentric-10K)
and download it:

```bash
hf auth login
hf download builddotai/Egocentric-10K --repo-type dataset --local-dir /path/to/egocentric10k_download
```

Every `factory_<###>/workers/worker_<###>/*.tar` holds the clips of one worker as `<clip>.mp4`. Untar them and
extract the frames of every clip to a folder with the name of the clip:

```
/path/to/egocentric10k/
  factory_<###>/workers/worker_<###>/<clip>/frame_*.jpg
  e.g. factory_001/workers/worker_001/factory001_worker001_00001/frame_000001.jpg
```
