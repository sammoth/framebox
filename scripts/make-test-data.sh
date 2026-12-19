#!/bin/zsh
# Extracts three consecutive frames (f01-f03.png) from a video into test-data/frames, for the
# Python parity tests and the Swift fixtures.  usage: make-test-data.sh <video> [start seconds]
set -euo pipefail
ROOT="${0:A:h:h}"
OUT="$ROOT/test-data/frames"
mkdir -p "$OUT"
ffmpeg -v error -y -ss "${2:-0}" -i "$1" -vf "select='lte(n,2)',format=rgb24" -fps_mode passthrough "$OUT/f%02d.png"
ls "$OUT"
