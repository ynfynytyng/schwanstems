#!/usr/bin/env python3
"""An independent Python version of the separation pipeline, used to check the C++ engine.

  reference_separate.py input.wav model.onnx cli-output-folder --stems a,b,c [--fft --hop --chunk --step]

Runs the same model over the same file with NumPy and ONNX Runtime, then compares the result with
the stems the C++ command-line tool wrote. Exits non-zero if they differ.
"""
import argparse
import json
import os
import sys

import numpy as np
import onnxruntime as ort
import soundfile as sf

p = argparse.ArgumentParser()
p.add_argument("input")
p.add_argument("model")
p.add_argument("cli_output")
p.add_argument("--stems", required=True)
p.add_argument("--fft", type=int, default=2048)
p.add_argument("--hop", type=int, default=512)
p.add_argument("--chunk", type=int, default=176400)
p.add_argument("--step", type=float, default=0.5)
p.add_argument("--no-exact-sum", action="store_true")
p.add_argument("--tolerance", type=float, default=2e-4)
a = p.parse_args()

stems = a.stems.split(",")
nfft, hop, chunk = a.fft, a.hop, a.chunk
frames = 1 + chunk // hop
valid = min(chunk, hop * (frames - 1))
window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(nfft) / nfft)).astype(np.float64)


def stft(x):
    """torch.stft(center=True, pad_mode='reflect', periodic Hann): returns [bins, frames]."""
    padded = np.pad(x, nfft // 2, mode="reflect")
    cols = [np.fft.rfft(padded[t * hop : t * hop + nfft] * window) for t in range(frames)]
    return np.stack(cols, axis=1)


def istft(spec):
    """torch.istft(center=True): returns hop * (frames - 1) samples."""
    out = np.zeros(nfft + hop * (frames - 1))
    env = np.zeros_like(out)
    for t in range(frames):
        out[t * hop : t * hop + nfft] += np.fft.irfft(spec[:, t], nfft) * window
        env[t * hop : t * hop + nfft] += window**2
    half = nfft // 2
    return (out[half : half + hop * (frames - 1)] / env[half : half + hop * (frames - 1)])


mix, rate = sf.read(a.input, dtype="float32", always_2d=True)
mix = mix.T.astype(np.float64)                 # [2, samples]
if mix.shape[0] == 1:
    mix = np.repeat(mix, 2, axis=0)
total = mix.shape[1]

step = int(round(valid * a.step))
step = max(valid // 8, min(valid - 64, step))
fade = min(valid - step, valid // 2)
count = 1
while (count - 1) * step + valid < total:
    count += 1

session = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
result = np.zeros((len(stems), 2, (count - 1) * step + valid))
weights = np.zeros((count - 1) * step + valid)

for c in range(count):
    offset = c * step
    piece = np.zeros((2, chunk))
    available = max(0, min(chunk, total - offset))
    piece[:, :available] = mix[:, offset : offset + available]

    if np.max(np.abs(piece)) < 1e-4:
        # The engine does not run the network on a silent chunk; its stems are silent there.
        out_re = out_im = np.zeros((1, len(stems), 2, nfft // 2 + 1, frames), dtype=np.float32)
    else:
        spec = np.stack([stft(piece[0]), stft(piece[1])])[None]        # [1, 2, bins, frames]
        out_re, out_im = session.run(
            ["out_spec_real", "out_spec_imag"],
            {"spec_real": spec.real.astype(np.float32), "spec_imag": spec.imag.astype(np.float32)},
        )
        assert out_re.shape == (1, len(stems), 2, nfft // 2 + 1, frames), out_re.shape

    n = np.arange(valid)
    w = np.ones(valid)
    if c > 0:
        w = np.where(n < fade, np.sin(0.5 * np.pi * (n + 0.5) / fade), w)
    if c < count - 1:
        w = np.where(n >= valid - fade, np.sin(0.5 * np.pi * ((valid - n) - 0.5) / fade), w)
    w = w**2

    for s in range(len(stems)):
        for ch in range(2):
            audio = istft(out_re[0, s, ch].astype(np.float64) + 1j * out_im[0, s, ch].astype(np.float64))
            result[s, ch, offset : offset + valid] += audio[:valid] * w
    weights[offset : offset + valid] += w

result = result[:, :, :total] / weights[:total]

if not a.no_exact_sum and "other" in stems:
    result[stems.index("other")] += mix - result.sum(axis=0)

index = json.load(open(os.path.join(a.cli_output, "stems.json")))
worst = 0.0
for entry in index["stems"]:
    got, got_rate = sf.read(os.path.join(a.cli_output, entry["file"]), dtype="float32", always_2d=True)
    want = result[stems.index(entry["name"])].T
    if got.shape != want.shape:
        sys.exit(f"{entry['name']}: C++ wrote {got.shape}, reference has {want.shape}")
    diff = float(np.max(np.abs(got - want)))
    scale = float(np.max(np.abs(want))) or 1.0
    worst = max(worst, diff)
    noise = float(np.sqrt(np.mean((got - want) ** 2)))
    level = float(np.sqrt(np.mean(want**2)))
    match = "" if noise == 0 or level == 0 else f", agreement {20 * np.log10(level / noise):.0f} dB"
    print(f"{entry['name']:>8}: max difference {diff:.2e} (peak {scale:.3f}{match})")

if worst > a.tolerance:
    sys.exit(f"FAILED: the C++ engine differs from the reference by {worst:.2e}")
print(f"OK: C++ and reference agree to within {worst:.2e}")
