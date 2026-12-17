#!/bin/bash
# Download PointOdyssey (train + test) from Hugging Face (aharley/pointodyssey) and extract it.
# Usage: bash data_preparation/pointodyssey/download.sh /path/to/PointOdyssey
set -e
ROOT=${1:?usage: download.sh /path/to/PointOdyssey}
URL=https://huggingface.co/datasets/aharley/pointodyssey/resolve/main
FILES="test.tar.gz train.tar.gz.partaa train.tar.gz.partab train.tar.gz.partac train.tar.gz.partad"

mkdir -p "$ROOT/_tars"
cd "$ROOT/_tars"
for f in $FILES; do
    curl -L -C - --retry 5 -o "$f" "$URL/$f" &   # resumable; re-run the script if a download stops
done
wait

cd "$ROOT"
[ -d test ] || tar -xzf _tars/test.tar.gz -C "$ROOT"
[ -d train ] || cat _tars/train.tar.gz.part?? | tar -xz -C "$ROOT"
echo "test sequences: $(ls "$ROOT/test" | wc -l), train sequences: $(ls "$ROOT/train" | wc -l)"
echo "the archives in $ROOT/_tars can be deleted"
