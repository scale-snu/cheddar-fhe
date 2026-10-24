#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
output_dir="${1:-"$script_dir/../build/generated-parameters"}"
mkdir -p "$output_dir"

# Defaults: scale 35, sparse h=32, EvalMod=8, CtS=4, StC=3.
python3 -B "$script_dir/generate_parameters.py" \
  --output "$output_dir/bootparam_35.json"

# The same EvalMod defaults with different application scales and level counts.
python3 -B "$script_dir/generate_parameters.py" \
  --log-scale 30 --normal-level 22 \
  --output "$output_dir/bootparam_30.json"
python3 -B "$script_dir/generate_parameters.py" \
  --log-scale 40 --normal-level 16 \
  --output "$output_dir/bootparam_40.json"

# Explicit h=64 range example: |I| <= 27, EvalMod=9 (no inferred DFR target).
python3 -B "$script_dir/generate_parameters.py" \
  --log-scale 40 --normal-level 15 --sparse-hamming-weight 64 \
  --method continuous --degree 31 --num-double-angle 4 \
  --max-rounding-int 27 \
  --output "$output_dir/bootparam_40_h64.json"
