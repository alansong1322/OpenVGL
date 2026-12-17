#!/bin/bash
# Extract every <scan>/<type>.zip in place (into <scan>/<type>/...).
# Usage: bash data_preparation/matterport3d/extract.sh /path/to/matterport3d/v1/scans [num_parallel_jobs]
set -e
ROOT=$1
JOBS=${2:-8}
[ -d "$ROOT" ] || { echo "usage: $0 /path/to/matterport3d/v1/scans [num_parallel_jobs]"; exit 1; }
cd "$ROOT"
# the zips store their entries as <scan>/<type>/..., so extract relative to the scans folder
ls */*.zip | xargs -P "$JOBS" -I{} sh -c 'unzip -o -q "{}" -d . && echo "extracted {}"'
echo "done: $(ls -d */undistorted_color_images | wc -l) scans with color images"
