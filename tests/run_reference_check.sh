#!/bin/bash
# Checks the C++ engine against the independent Python version in reference_separate.py.
#
#   tests/run_reference_check.sh <path to schwanstems-cli> <scratch folder>
#
# Needs Python with: onnx onnxruntime numpy soundfile
set -euo pipefail

CLI="$1"
SCRATCH="$2"
HERE="$(cd "$(dirname "$0")" && pwd)"
SPEC=(--stems bass,other,vocals --fft 512 --hop 128 --chunk 16384)

mkdir -p "$SCRATCH"
python3 "$HERE/make_test_model.py" "$SCRATCH/random.onnx" --mode random

python3 - "$SCRATCH/reference-input.wav" <<'PY'
import sys
import numpy as np
import soundfile as sf

rng = np.random.default_rng(3)
n = 100003
t = np.arange(n) / 44100
left = 0.4 * np.sin(2 * np.pi * 220 * t) + 0.2 * rng.standard_normal(n)
right = 0.3 * np.sin(2 * np.pi * 3000 * t * (1 + 0.2 * t)) + 0.1 * rng.standard_normal(n)
sf.write(sys.argv[1], np.stack([left, right], 1).astype("float32"), 44100, subtype="FLOAT")
PY

for step in 0.5 0.75; do
    echo "--- step $step"
    rm -rf "$SCRATCH/reference-out"
    "$CLI" "$SCRATCH/reference-input.wav" "$SCRATCH/reference-out" --model "$SCRATCH/random.onnx" "${SPEC[@]}" --step "$step" --threads 1 > /dev/null
    python3 "$HERE/reference_separate.py" "$SCRATCH/reference-input.wav" "$SCRATCH/random.onnx" "$SCRATCH/reference-out" "${SPEC[@]}" --step "$step"
done

echo "--- exact-sum off"
rm -rf "$SCRATCH/reference-out"
"$CLI" "$SCRATCH/reference-input.wav" "$SCRATCH/reference-out" --model "$SCRATCH/random.onnx" "${SPEC[@]}" --no-exact-sum --threads 1 > /dev/null
python3 "$HERE/reference_separate.py" "$SCRATCH/reference-input.wav" "$SCRATCH/random.onnx" "$SCRATCH/reference-out" "${SPEC[@]}" --no-exact-sum
