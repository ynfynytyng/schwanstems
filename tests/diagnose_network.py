#!/usr/bin/env python3
"""Explains a mismatch between tools/bsroformer.py and a published ONNX file of the same model.

  diagnose_network.py <checkpoint> <reference.onnx> --stems bass,drums,... --chunk-samples 176400

Runs both on the same spectrogram and prints, stem against stem, how closely they agree, plus the
same comparison for a few plausible variations (stems in another order, the two transformers of
each layer the other way round, and so on). It changes nothing; it is only run when the check in
the Models workflow fails.

Needs: torch onnxruntime numpy
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import bsroformer  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("checkpoint")
p.add_argument("onnx")
p.add_argument("--stems", required=True)
p.add_argument("--chunk-samples", type=int, required=True)
a = p.parse_args()

stems = a.stems.split(",")
n_fft, hop = 2048, 512

state = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
print(f"checkpoint: {len(state)} tensors; dtypes {sorted({str(v.dtype) for v in state.values()})}")
for key in list(state)[:3] + [k for k in state if "rotary" in k][:2] + [k for k in state if k.startswith("final_norm")]:
    v = state[key].float()
    print(f"  {key}: shape {tuple(v.shape)}, mean {float(v.mean()):+.4f}, std {float(v.std()):.4f}, first {v.flatten()[:4].tolist()}")
rotary = [v for k, v in state.items() if k.endswith("rotary_embed.freqs")]
print(f"  rotary tables: {len(rotary)}, all time tables equal: "
      f"{all(torch.equal(state['layers.0.0.layers.0.0.rotary_embed.freqs'], state[f'layers.{i}.0.layers.0.0.rotary_embed.freqs']) for i in range(12))}, "
      f"time == freq: {torch.equal(state['layers.0.0.layers.0.0.rotary_embed.freqs'], state['layers.0.1.layers.0.0.rotary_embed.freqs'])}")

session = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
for item in session.get_inputs():
    print(f"onnx input  {item.name}: {item.shape} {item.type}")
for item in session.get_outputs():
    print(f"onnx output {item.name}: {item.shape} {item.type}")
meta = session.get_modelmeta()
print(f"onnx producer: {meta.producer_name}")
for key, value in meta.custom_metadata_map.items():
    print(f"  metadata {key}: {value[:300]}")

# A music-like test signal: notes with harmonics and slow level changes over a noise floor, and
# nothing at DC.
generator = torch.Generator().manual_seed(1)
time = torch.arange(a.chunk_samples) / 44100.0
audio = torch.zeros(2, a.chunk_samples)
for i, frequency in enumerate([55.0, 220.0, 329.6, 880.0, 1760.0]):
    envelope = 0.5 + 0.5 * torch.sin(2 * torch.pi * (0.3 + 0.2 * i) * time + i)
    tone = sum(torch.sin(2 * torch.pi * frequency * h * time + i * h) / h for h in range(1, 6))
    audio[0] += 0.06 * envelope * tone
    audio[1] += 0.06 * (1 - 0.1 * i) * envelope * tone
audio += 0.01 * torch.randn(2, a.chunk_samples, generator=generator)
spec = torch.stft(audio, n_fft, hop, n_fft, window=torch.hann_window(n_fft), return_complex=True)
real, imag = spec.real.unsqueeze(0).contiguous(), spec.imag.unsqueeze(0).contiguous()

ref_real, ref_imag = session.run(["out_spec_real", "out_spec_imag"], {"spec_real": real.numpy(), "spec_imag": imag.numpy()})
ref = ref_real + 1j * ref_imag                        # [1, n, 2, f, t]
mix = (real + 1j * imag).numpy()                       # [1, 2, f, t]


def db(want, got):
    noise = np.sqrt(np.mean(np.abs(want - got) ** 2))
    level = np.sqrt(np.mean(np.abs(want) ** 2))
    return 99.0 if noise == 0 else 20 * np.log10(max(level, 1e-12) / noise)


def level(x):
    return 20 * np.log10(np.sqrt(np.mean(np.abs(x) ** 2)) + 1e-12)


print(f"\ninput level {level(mix):.1f} dB")
print("reference: per-stem level " + ", ".join(f"{s} {level(ref[0, i]):.1f}" for i, s in enumerate(stems)))
print(f"reference: stems added together vs the input: {db(mix[0], ref[0].sum(0)):.1f} dB")


def run(model):
    with torch.no_grad():
        out_real, out_imag = model(real, imag)
    return out_real.numpy() + 1j * out_imag.numpy()


def report(label, out):
    print(f"\n{label}")
    print("  per-stem level " + ", ".join(f"{s} {level(out[0, i]):.1f}" for i, s in enumerate(stems)))
    print(f"  stems added together vs the input: {db(mix[0], out[0].sum(0)):.1f} dB")
    print("  agreement in dB, rows = reference stems, columns = this network's stems:")
    for i, s in enumerate(stems):
        print(f"    {s:>8} " + " ".join(f"{db(ref[0, i], out[0, j]):6.1f}" for j in range(len(stems))))
    print(f"  same order, channels swapped: {db(ref[0], out[0][:, ::-1]):.1f} dB; conjugated: {db(ref[0], np.conj(out[0])):.1f} dB; "
          f"overall: {db(ref[0], out[0]):.1f} dB")
    regions = [("bin 0 (DC)", slice(0, 1)), ("bins 1-4", slice(1, 5)), ("bins 5-50", slice(5, 51)),
               ("bins 51-400", slice(51, 401)), ("bins 401-1024", slice(401, 1025))]
    print("  by frequency: " + "; ".join(
        f"{name} {db(ref[0][:, :, r], out[0][:, :, r]):.1f} dB (ref {level(ref[0][:, :, r]):.0f}, this {level(out[0][:, :, r]):.0f})"
        for name, r in regions))
    frames = ref.shape[-1]
    spans = [("first 10 frames", slice(0, 10)), ("middle", slice(10, frames - 10)), ("last 10 frames", slice(frames - 10, frames))]
    print("  by time: " + "; ".join(f"{name} {db(ref[0][..., r], out[0][..., r]):.1f} dB" for name, r in spans))


def build():
    model = bsroformer.BSRoformer(num_stems=len(stems)).eval()
    model.load_state_dict(state, strict=True)
    return model


report("tools/bsroformer.py as written", run(build()))

# Variation: within each layer, the first transformer works along frequency and the second along time.
model = build()
original_forward = bsroformer.BSRoformer.forward


def swapped_axes(self, spec_real, spec_imag):
    layers = self.layers
    self.layers = torch.nn.ModuleList([torch.nn.ModuleList([Along(pair[0], "freq"), Along(pair[1], "time")]) for pair in layers])
    try:
        return original_forward(self, spec_real, spec_imag)
    finally:
        self.layers = layers


class Along(torch.nn.Module):
    """Runs a transformer along the other axis than the one the caller laid the tokens out for."""

    def __init__(self, inner, axis):
        super().__init__()
        self.inner, self.axis = inner, axis

    def forward(self, x):                       # caller passes [bands, t, d] first, then [t, bands, d]
        return self.inner(x.transpose(0, 1)).transpose(0, 1)


with torch.no_grad():
    out = swapped_axes(model, real, imag)
report("variation: first transformer along frequency, second along time", out[0].numpy() + 1j * out[1].numpy())

# Variation: no gates on the attention output.
model = build()
for pair in model.layers:
    for transformer in pair:
        attention = transformer.layers[0][0]
        attention.to_gates.weight.data.zero_()
        attention.to_gates.bias.data.fill_(20.0)       # sigmoid(20) = 1
report("variation: attention gates forced open", run(model))

# Variation: no rotary position embedding.
model = build()
for pair in model.layers:
    for transformer in pair:
        transformer.layers[0][0].rotary_embed = torch.nn.Identity()
report("variation: no rotary position embedding", run(model))
