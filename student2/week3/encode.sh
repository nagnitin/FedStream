#!/usr/bin/env bash
set -eu
source_video="${1:?Pass the path of the local test video}"
folder="${2:?Pass a fresh segment directory}"
mkdir "$folder"
for rate in 300 750 1200 1850 2850 4300; do
    ffmpeg -loglevel error -stream_loop -1 -threads 1 -i "$source_video" -an -t 192 \
        -vf scale=320:180,fps=10 -vcodec libx264 -threads 1 -preset ultrafast -g 40 \
        -b:v "${rate}k" -minrate "${rate}k" -maxrate "${rate}k" -bufsize "${rate}k" \
        -x264-params nal-hrd=cbr:scenecut=0 -f segment -segment_time 4 \
        -reset_timestamps 1 "$folder/$rate-%02d.mp4"
done
