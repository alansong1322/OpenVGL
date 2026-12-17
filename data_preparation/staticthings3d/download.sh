#!/bin/bash
# Download the raw StaticThings3D release (Schroeppel et al., 3DV 2022) from the University of Freiburg.
# Usage: bash data_preparation/staticthings3d/download.sh /path/to/staticthings3d
set -e
ROOT=${1:?usage: download.sh /path/to/staticthings3d}
URL=https://lmb.informatik.uni-freiburg.de/data/StaticThings3D_3DV22

mkdir -p "$ROOT"
cd "$ROOT"
for part in depths frames_cleanpass frames_finalpass intrinsics poses; do
    if [ -d "$part" ]; then
        echo "$part already extracted, skipping"
        continue
    fi
    wget -c --no-check-certificate "$URL/$part.tar.bz2"   # resumable; re-run the script if a download stops
    tar -xjf "$part.tar.bz2"
    rm "$part.tar.bz2"
done
echo "sequences: $(find "$ROOT/intrinsics/TRAIN" -mindepth 2 -maxdepth 2 -type d | wc -l) (expected 2250)"
