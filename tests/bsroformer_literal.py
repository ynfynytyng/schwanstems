#!/usr/bin/env python3
"""Checks tools/bsroformer.py against a second, literal write-up of the same network.

tools/bsroformer.py is shaped for conversion (plain operations, fixed sizes). This file writes the
same network the textbook way, with einops patterns, PyTorch's own attention, normalisation and
GLU, and the rotary_embedding_torch library, and confirms that both give the same output for the
same (random) weights.

  bsroformer_literal.py [--stems 6] [--frames 40]

Needs: torch einops rotary_embedding_torch
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from einops import pack, rearrange, unpack
from rotary_embedding_torch import RotaryEmbedding
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import bsroformer  # noqa: E402

BANDS = bsroformer.FREQS_PER_BAND


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.normalize(x, dim=-1) * self.scale * self.gamma


class Attention(nn.Module):
    def __init__(self, dim, heads, dim_head, rotary_embed):
        super().__init__()
        self.heads = heads
        self.rotary_embed = rotary_embed
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, heads * dim_head * 3, bias=False)
        self.to_gates = nn.Linear(dim, heads)
        self.to_out = nn.Sequential(nn.Linear(heads * dim_head, dim, bias=False), nn.Dropout(0.0))

    def forward(self, x):
        x = self.norm(x)
        q, k, v = rearrange(self.to_qkv(x), "b n (qkv h d) -> qkv b h n d", qkv=3, h=self.heads)
        q = self.rotary_embed.rotate_queries_or_keys(q)
        k = self.rotary_embed.rotate_queries_or_keys(k)
        out = F.scaled_dot_product_attention(q, k, v)
        gates = self.to_gates(x)
        out = out * rearrange(gates, "b n h -> b h n 1").sigmoid()
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        self.net = nn.Sequential(RMSNorm(dim), nn.Linear(dim, dim * mult), nn.GELU(), nn.Dropout(0.0),
                                 nn.Linear(dim * mult, dim), nn.Dropout(0.0))

    def forward(self, x):
        return self.net(x)


class Transformer(nn.Module):
    def __init__(self, dim, heads, dim_head, rotary_embed):
        super().__init__()
        self.layers = nn.ModuleList([nn.ModuleList([Attention(dim, heads, dim_head, rotary_embed), FeedForward(dim)])])

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return x


class BandSplit(nn.Module):
    def __init__(self, dim, dim_inputs):
        super().__init__()
        self.dim_inputs = dim_inputs
        self.to_features = nn.ModuleList([nn.Sequential(RMSNorm(d), nn.Linear(d, dim)) for d in dim_inputs])

    def forward(self, x):
        return torch.stack([net(piece) for piece, net in zip(x.split(self.dim_inputs, dim=-1), self.to_features)], dim=-2)


class MaskEstimator(nn.Module):
    def __init__(self, dim, dim_inputs):
        super().__init__()
        self.to_freqs = nn.ModuleList([
            nn.Sequential(nn.Sequential(nn.Linear(dim, dim * 4), nn.Tanh(), nn.Linear(dim * 4, d * 2)), nn.GLU(dim=-1))
            for d in dim_inputs
        ])

    def forward(self, x):
        return torch.cat([mlp(band) for band, mlp in zip(x.unbind(dim=-2), self.to_freqs)], dim=-1)


class Literal(nn.Module):
    def __init__(self, num_stems, dim=256, depth=12, heads=8, dim_head=64):
        super().__init__()
        time_rotary, freq_rotary = RotaryEmbedding(dim=dim_head), RotaryEmbedding(dim=dim_head)
        self.layers = nn.ModuleList([
            nn.ModuleList([Transformer(dim, heads, dim_head, time_rotary), Transformer(dim, heads, dim_head, freq_rotary)])
            for _ in range(depth)
        ])
        self.final_norm = RMSNorm(dim)
        dim_inputs = tuple(2 * f * 2 for f in BANDS)
        self.band_split = BandSplit(dim, dim_inputs)
        self.mask_estimators = nn.ModuleList([MaskEstimator(dim, dim_inputs) for _ in range(num_stems)])

    def forward(self, spec):                    # complex [b, s, f, t]
        stft_repr = torch.view_as_real(spec)                            # b s f t c
        stft_repr = rearrange(stft_repr, "b s f t c -> b (f s) t c")
        x = rearrange(stft_repr, "b f t c -> b t (f c)")
        x = self.band_split(x)

        for time_transformer, freq_transformer in self.layers:
            x = rearrange(x, "b t f d -> b f t d")
            x, ps = pack([x], "* t d")
            x = time_transformer(x)
            x, = unpack(x, ps, "* t d")
            x = rearrange(x, "b f t d -> b t f d")
            x, ps = pack([x], "* f d")
            x = freq_transformer(x)
            x, = unpack(x, ps, "* f d")

        x = self.final_norm(x)
        mask = torch.stack([fn(x) for fn in self.mask_estimators], dim=1)
        mask = rearrange(mask, "b n t (f c) -> b n f t c", c=2)
        stft_repr = rearrange(stft_repr, "b f t c -> b 1 f t c")
        out = torch.view_as_complex(stft_repr.contiguous()) * torch.view_as_complex(mask.contiguous())
        return rearrange(out, "b n (f s) t -> b n s f t", s=2)


p = argparse.ArgumentParser()
p.add_argument("--stems", type=int, default=6)
p.add_argument("--frames", type=int, default=40)
a = p.parse_args()

torch.manual_seed(3)
literal = Literal(a.stems).eval()

# Random weights everywhere, including the normalisation gains (which start out as all ones).
with torch.no_grad():
    for name, value in literal.named_parameters():
        if name.endswith("gamma"):
            value.copy_(1.0 + 0.3 * torch.randn_like(value))
        elif not name.endswith("freqs"):
            value.copy_(value + 0.05 * torch.randn_like(value))

converted = bsroformer.BSRoformer(num_stems=a.stems).eval()
state = {k: v for k, v in literal.state_dict().items()}
result = converted.load_state_dict(state, strict=False)
if result.missing_keys or result.unexpected_keys:
    print("missing:", result.missing_keys[:8])
    print("unexpected:", result.unexpected_keys[:8])
    sys.exit("FAILED: the two write-ups do not have the same parameters.")

spec = torch.randn(1, 2, 1025, a.frames, dtype=torch.complex64)
with torch.no_grad():
    want = literal(spec)
    got_real, got_imag = converted(spec.real.contiguous(), spec.imag.contiguous())

difference = max(float((got_real - want.real).abs().max()), float((got_imag - want.imag).abs().max()))
peak = float(want.abs().max())
print(f"{a.stems} stems, {a.frames} frames: max difference {difference:.2e} (peak {peak:.3f})")
if difference > 1e-4 * peak:
    sys.exit("FAILED: tools/bsroformer.py does not match the literal write-up.")
print("OK: tools/bsroformer.py matches the literal write-up")
