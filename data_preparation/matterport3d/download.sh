#!/bin/bash
# Download the Matterport3D file types used for camera & geometry training / evaluation.
# Usage: bash data_preparation/matterport3d/download.sh /path/to/download_mp.py /path/to/matterport3d
# download_mp.py is the official script you receive after agreeing to the Matterport3D Terms of Use.
# The script skips zips that are already complete, so it can be rerun after an interruption.
set -e
DOWNLOAD_MP=$1
OUT=$2
[ -f "$DOWNLOAD_MP" ] && [ -n "$OUT" ] || { echo "usage: $0 /path/to/download_mp.py /path/to/matterport3d"; exit 1; }
mkdir -p "$OUT"
# download_mp.py asks to press a key to confirm the Terms of Use (once per prompt)
printf '\n\n\n' | python3 "$DOWNLOAD_MP" -o "$OUT" --id ALL --type \
    undistorted_camera_parameters undistorted_color_images undistorted_depth_images \
    image_overlap_data house_segmentations
