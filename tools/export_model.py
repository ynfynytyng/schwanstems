#!/usr/bin/env python3
"""Converts a Band-Split RoFormer checkpoint into the ONNX layout SchwanStems runs.

  export_model.py --checkpoint syn_mss1.pth --stems synth --sample-rate 48000 \\
                  --chunk-samples 240000 --output schwanstems_synth.onnx

The file takes and returns spectrograms (the plugin does the STFT and its inverse):

  inputs   spec_real, spec_imag           float32 [1, 2, bins, frames]
  outputs  out_spec_real, out_spec_imag   float32 [1, stems, 2, bins, frames]

The network itself is tools/bsroformer.py; only the weights come from the checkpoint, and they
are loaded as plain tensors. Checks, each of which stops the conversion if it fails:

  * the checkpoint has exactly the parameters the network expects (strict load);
  * with --compare-onnx, the network gives the same numbers as an existing ONNX file of the same
    model (used to confirm tools/bsroformer.py against the published six-stem conversion, which
    was made from the original implementation);
  * the ONNX file it writes gives the same numbers as PyTorch.

--random uses random weights instead of a checkpoint, to test the conversion itself.
Needs: torch onnx onnxruntime numpy
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bsroformer import BSRoformer  # noqa: E402

N_FFT, HOP = 2048, 512

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--checkpoint", help="state dict (.pth / .ckpt)")
p.add_argument("--random", action="store_true", help="random weights instead of a checkpoint")
p.add_argument("--stems", required=True, help="comma-separated stem names, in the network's output order")
p.add_argument("--sample-rate", type=int, required=True, help="sample rate the model was trained at")
p.add_argument("--chunk-samples", type=int, required=True, help="samples per chunk the plugin will feed it")
p.add_argument("--output", help="ONNX file to write")
p.add_argument("--compare-onnx", help="existing ONNX file of the same model (same chunk length) to compare with")
p.add_argument("--compare-tolerance", type=float, default=1e-3, help="allowed difference relative to the peak")
p.add_argument("--opset", type=int, default=17)
p.add_argument("--model-id", default="")
p.add_argument("--zero-dc", action="store_true",
               help="silence the 0 Hz bin of every stem, as the usual implementation of the six-stem model does")
p.add_argument("--dim", type=int, default=256, help="network width (only for --random test models)")
p.add_argument("--depth", type=int, default=12, help="number of layers (only for --random test models)")
a = p.parse_args()

stems = a.stems.split(",")
bins = N_FFT // 2 + 1
frames = 1 + a.chunk_samples // HOP

torch.manual_seed(0)
if (a.dim, a.depth) != (256, 12) and not a.random:
    sys.exit("--dim and --depth only make sense with --random; real checkpoints fix both.")
model = BSRoformer(num_stems=len(stems), dim=a.dim, depth=a.depth, zero_dc=a.zero_dc)

if a.random:
    print("Using random weights")
elif a.checkpoint:
    # weights_only: a checkpoint is someone else's pickle, so load tensors and nothing else.
    state = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state and not any(k.startswith("layers.") for k in state):
        state = state["state_dict"]
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys or result.unexpected_keys:
        print(f"Missing from the checkpoint ({len(result.missing_keys)}): {result.missing_keys[:12]}")
        print(f"Not expected by the network ({len(result.unexpected_keys)}): {result.unexpected_keys[:12]}")
        sys.exit("FAILED: the checkpoint does not match the network in tools/bsroformer.py.")
    print(f"Loaded {a.checkpoint}: {sum(v.numel() for v in state.values()) / 1e6:.1f} M values")
else:
    sys.exit("Give --checkpoint or --random")

model.eval()

# A music-like test input: notes with harmonics and slow level changes over a noise floor.
generator = torch.Generator().manual_seed(1)
time = torch.arange(a.chunk_samples) / a.sample_rate
audio = torch.zeros(2, a.chunk_samples)
for i, frequency in enumerate([55.0, 220.0, 329.6, 880.0, 1760.0]):
    envelope = 0.5 + 0.5 * torch.sin(2 * torch.pi * (0.3 + 0.2 * i) * time + i)
    tone = sum(torch.sin(2 * torch.pi * frequency * h * time + i * h) / h for h in range(1, 6))
    audio[0] += 0.06 * envelope * tone
    audio[1] += 0.06 * (1 - 0.1 * i) * envelope * tone
audio += 0.01 * torch.randn(2, a.chunk_samples, generator=generator)
spec = torch.stft(audio, N_FFT, HOP, N_FFT, window=torch.hann_window(N_FFT), return_complex=True)
spec_real, spec_imag = spec.real.unsqueeze(0).contiguous(), spec.imag.unsqueeze(0).contiguous()
assert spec_real.shape == (1, 2, bins, frames), spec_real.shape

with torch.no_grad():
    out_real, out_imag = model(spec_real, spec_imag)
assert out_real.shape == (1, len(stems), 2, bins, frames), out_real.shape
peak = max(float(out_real.abs().max()), float(out_imag.abs().max()), 1e-6)

import onnxruntime as ort  # noqa: E402


def run_onnx(path):
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return session.run(["out_spec_real", "out_spec_imag"], {"spec_real": spec_real.numpy(), "spec_imag": spec_imag.numpy()})


def compare(label, got, tolerance, skip_dc=False):
    got_real, got_imag = got
    want_real, want_imag = out_real.numpy(), out_imag.numpy()
    if skip_dc:
        got_real, got_imag, want_real, want_imag = (x[..., 1:, :] for x in (got_real, got_imag, want_real, want_imag))
    difference = max(float(np.abs(got_real - want_real).max()), float(np.abs(got_imag - want_imag).max()))
    noise = float(np.sqrt(np.mean((got_real - want_real) ** 2)))
    level = float(np.sqrt(np.mean(want_real ** 2)))
    agreement = 20 * np.log10(level / noise) if noise > 0 and level > 0 else float("inf")
    print(f"{label}: max difference {difference:.2e} (peak {peak:.3f}), agreement {agreement:.0f} dB")
    if difference > tolerance * peak:
        sys.exit(f"FAILED: {label} differ by more than {tolerance:g} of the peak.")


if a.compare_onnx:
    # The published six-stem file was converted from an implementation that also sets the DC bin
    # (0 Hz) of every stem to zero. With --zero-dc this network does the same and every bin is
    # compared; without it (as the X-LANCE models were trained) that one bin is left out.
    reference = run_onnx(a.compare_onnx)
    dc = float(np.abs(reference[0][..., 0, :]).max())
    print(f"{Path(a.compare_onnx).name}: largest value in the DC bin {dc:.2e}")
    compare(f"tools/bsroformer.py vs {Path(a.compare_onnx).name}" + ("" if a.zero_dc else ", DC bin aside"),
            reference, a.compare_tolerance, skip_dc=not a.zero_dc)

if not a.output:
    sys.exit(0)

output = Path(a.output)
output.parent.mkdir(parents=True, exist_ok=True)

with torch.no_grad():
    torch.onnx.export(
        model, (spec_real, spec_imag), str(output),
        input_names=["spec_real", "spec_imag"],
        output_names=["out_spec_real", "out_spec_imag"],
        opset_version=a.opset, do_constant_folding=True, dynamo=False,
    )

import onnx  # noqa: E402

proto = onnx.load(str(output))
metadata = {
    "schwanstems.id": a.model_id or output.stem,
    "schwanstems.stems": ",".join(stems),
    "schwanstems.sample_rate": str(a.sample_rate),
    "schwanstems.fft": str(N_FFT),
    "schwanstems.hop": str(HOP),
    "schwanstems.chunk_samples": str(a.chunk_samples),
    "schwanstems.source_checkpoint": "random" if a.random else Path(a.checkpoint).name,
    "schwanstems.zero_dc": str(a.zero_dc).lower(),
}
del proto.metadata_props[:]
for key, value in metadata.items():
    entry = proto.metadata_props.add()
    entry.key, entry.value = key, value
onnx.save(proto, str(output))
onnx.checker.check_model(str(output))

compare("ONNX Runtime vs PyTorch", run_onnx(output), 1e-3)

operators = {}
for node in proto.graph.node:
    operators[node.op_type] = operators.get(node.op_type, 0) + 1

digest = hashlib.sha256(output.read_bytes()).hexdigest()
summary = dict(metadata, file=output.name, bytes=output.stat().st_size, sha256=digest, bins=bins, frames=frames,
               operators=dict(sorted(operators.items(), key=lambda kv: -kv[1])))
Path(str(output) + ".json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
