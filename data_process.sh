#!/usr/bin/env bash
set -euo pipefail

CITY="${CITY:-beijing}"
DOWNSAMPLE_RATE="${DOWNSAMPLE_RATE:-0.5}"
SEED="${SEED:-12418}"

cd "$(dirname "$0")"
python3 -m data_preprocess.pipeline \
  --city "$CITY" \
  --downsample-rate "$DOWNSAMPLE_RATE" \
  --seed "$SEED"
