"""A compact Band-Split RoFormer, written for conversion to ONNX.

This is the network used by the "SW" six-stem separator and by the X-LANCE single-stem
separators (synth, orchestral, ...). Module and parameter names follow the original
implementation, so its checkpoints load directly with load_state_dict(strict=True); nothing from
the original code base is imported or run.

It differs from the original in two ways, neither of which changes the result:

  * It starts from a spectrogram and ends at a spectrogram. The STFT and inverse STFT are done by
    the plugin.
  * It is written with a small set of plain operations (matrix products, element-wise maths,
    reshapes) so that Core ML can take the whole graph.

The Models workflow confirms this file against the published ONNX conversion of the six-stem model
(made from the original implementation): given the six-stem checkpoint, the two agree to better
than 120 dB in every bin but DC, which that conversion zeroes and this one leaves alone.

Shapes:  spec_real, spec_imag [1, 2, bins, frames]  ->  [1, stems, 2, bins, frames] twice.
The number of frames is fixed when the file is converted.
"""
import numpy as np
import torch
from torch import nn

# 1025 bins split into 62 bands, narrow at the bottom and wide at the top.
FREQS_PER_BAND = (2,) * 24 + (4,) * 12 + (12,) * 8 + (24,) * 8 + (48,) * 8 + (128, 129)


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # F.normalize(x, dim=-1) * scale * gamma, spelled out.
        norm = torch.sqrt(torch.sum(x * x, dim=-1, keepdim=True))
        return x / torch.clamp(norm, min=1e-12) * (self.scale * self.gamma)


class RotaryEmbedding(nn.Module):
    """Rotary position embedding. `freqs` comes from the checkpoint."""

    def __init__(self, dim):
        super().__init__()
        self.freqs = nn.Parameter(1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim)), requires_grad=False)

        # rotate_half as a matrix: (x1, x2) -> (-x2, x1) for each consecutive pair.
        rotate = torch.zeros(dim, dim)
        for i in range(0, dim, 2):
            rotate[i + 1, i] = -1.0
            rotate[i, i + 1] = 1.0
        self.register_buffer("rotate", rotate, persistent=False)

    def forward(self, t):                               # t: [b, heads, n, dim]
        # The angles depend only on the sequence length, so they are worked out here with NumPy and
        # end up in the exported file as two constant tables.
        n = int(t.shape[-2])
        angles = np.arange(n, dtype=np.float64)[:, None] * self.freqs.detach().double().numpy()[None, :]
        angles = np.repeat(angles, 2, axis=-1)                                           # [n, dim]
        cos = torch.from_numpy(np.cos(angles).astype(np.float32))
        sin = torch.from_numpy(np.sin(angles).astype(np.float32))
        return t * cos + torch.matmul(t, self.rotate) * sin


class Attend(nn.Module):
    def forward(self, q, k, v):
        scale = float(int(q.shape[-1])) ** -0.5
        weights = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * scale, dim=-1)
        return torch.matmul(weights, v)


class Attention(nn.Module):
    def __init__(self, dim, heads, dim_head, rotary_embed):
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        self.rotary_embed = rotary_embed
        self.attend = Attend()
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, heads * dim_head * 3, bias=False)
        self.to_gates = nn.Linear(dim, heads)
        self.to_out = nn.Sequential(nn.Linear(heads * dim_head, dim, bias=False), nn.Identity())

    def forward(self, x):                               # x: [b, n, dim]
        b, n = int(x.shape[0]), int(x.shape[1])
        x = self.norm(x)

        # The linear layer's output is laid out as (q, k, v) x heads x dim_head.
        q, k, v = (part.reshape(b, n, self.heads, self.dim_head).permute(0, 2, 1, 3)
                   for part in self.to_qkv(x).split(self.heads * self.dim_head, dim=-1))
        q = self.rotary_embed(q)                        # each [b, heads, n, dim_head]
        k = self.rotary_embed(k)

        out = self.attend(q, k, v)
        gates = torch.sigmoid(self.to_gates(x)).permute(0, 2, 1).unsqueeze(-1)   # [b, heads, n, 1]
        out = (out * gates).permute(0, 2, 1, 3).reshape(b, n, self.heads * self.dim_head)
        return self.to_out(out)


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        # Indices match the original (norm, linear, GELU, dropout, linear, dropout).
        self.net = nn.Sequential(RMSNorm(dim), nn.Linear(dim, dim * mult), nn.GELU(), nn.Identity(),
                                 nn.Linear(dim * mult, dim), nn.Identity())

    def forward(self, x):
        return self.net(x)


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, rotary_embed):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.ModuleList([Attention(dim, heads, dim_head, rotary_embed), FeedForward(dim)])
            for _ in range(depth)
        ])

    def forward(self, x):
        for attention, feed_forward in self.layers:
            x = attention(x) + x
            x = feed_forward(x) + x
        return x


class BandSplit(nn.Module):
    def __init__(self, dim, dim_inputs):
        super().__init__()
        self.dim_inputs = dim_inputs
        self.to_features = nn.ModuleList([nn.Sequential(RMSNorm(d), nn.Linear(d, dim)) for d in dim_inputs])

    def forward(self, x):                               # [b, t, sum(dim_inputs)] -> [b, t, bands, dim]
        pieces = x.split(self.dim_inputs, dim=-1)
        return torch.stack([net(piece) for piece, net in zip(pieces, self.to_features)], dim=-2)


class GLU(nn.Module):
    def forward(self, x):
        half = int(x.shape[-1]) // 2
        return x[..., :half] * torch.sigmoid(x[..., half:])


class MaskEstimator(nn.Module):
    def __init__(self, dim, dim_inputs, expansion=4):
        super().__init__()
        self.to_freqs = nn.ModuleList([
            nn.Sequential(nn.Sequential(nn.Linear(dim, dim * expansion), nn.Tanh(), nn.Linear(dim * expansion, d * 2)), GLU())
            for d in dim_inputs
        ])

    def forward(self, x):                               # [b, t, bands, dim] -> [b, t, sum(dim_inputs)]
        bands = x.split(1, dim=-2)
        return torch.cat([net(band.squeeze(-2)) for band, net in zip(bands, self.to_freqs)], dim=-1)


class BSRoformer(nn.Module):
    def __init__(self, num_stems=1, dim=256, depth=12, heads=8, dim_head=64, freqs_per_band=FREQS_PER_BAND, zero_dc=False):
        super().__init__()
        self.num_stems = num_stems
        self.bins = sum(freqs_per_band)

        # The usual implementation of the six-stem model silences the 0 Hz bin of every stem.
        keep = torch.ones(self.bins, 1)
        if zero_dc:
            keep[0] = 0.0
        self.zero_dc = zero_dc
        self.register_buffer("keep_bins", keep, persistent=False)

        time_rotary = RotaryEmbedding(dim_head)
        freq_rotary = RotaryEmbedding(dim_head)
        self.layers = nn.ModuleList([
            nn.ModuleList([Transformer(dim, 1, heads, dim_head, time_rotary), Transformer(dim, 1, heads, dim_head, freq_rotary)])
            for _ in range(depth)
        ])
        self.final_norm = RMSNorm(dim)

        # Each band sees its bins for both channels, real and imaginary.
        dim_inputs = tuple(2 * 2 * f for f in freqs_per_band)
        self.band_split = BandSplit(dim, dim_inputs)
        self.mask_estimators = nn.ModuleList([MaskEstimator(dim, dim_inputs) for _ in range(num_stems)])

    def forward(self, spec_real, spec_imag):
        b, s, f, t = (int(v) for v in spec_real.shape)   # [1, 2, bins, frames]; fixed at conversion time

        # Order the values the way the original does: frame, then bin, then channel, then re/im.
        in_real = spec_real.permute(0, 2, 1, 3).reshape(b, f * s, t)       # [b, (f s), t]
        in_imag = spec_imag.permute(0, 2, 1, 3).reshape(b, f * s, t)
        x = torch.stack([in_real, in_imag], dim=-1).permute(0, 2, 1, 3).reshape(b, t, f * s * 2)

        x = self.band_split(x)                           # [b, t, bands, dim]
        bands, d = int(x.shape[2]), int(x.shape[3])

        for time_transformer, freq_transformer in self.layers:
            x = x.permute(0, 2, 1, 3).reshape(b * bands, t, d)
            x = time_transformer(x)
            x = x.reshape(b, bands, t, d).permute(0, 2, 1, 3).reshape(b * t, bands, d)
            x = freq_transformer(x)
            x = x.reshape(b, t, bands, d)

        x = self.final_norm(x)

        out_real, out_imag = [], []
        for estimator in self.mask_estimators:
            mask = estimator(x).reshape(b, t, f * s, 2).permute(0, 2, 1, 3)        # [b, (f s), t, 2]
            mask_real, mask_imag = (part.squeeze(-1) for part in mask.split(1, dim=-1))

            # Complex multiplication of the input spectrogram by the mask.
            real = in_real * mask_real - in_imag * mask_imag
            imag = in_real * mask_imag + in_imag * mask_real
            out_real.append(real.reshape(b, f, s, t).permute(0, 2, 1, 3))           # [b, s, f, t]
            out_imag.append(imag.reshape(b, f, s, t).permute(0, 2, 1, 3))

        out_real, out_imag = torch.stack(out_real, dim=1), torch.stack(out_imag, dim=1)     # [b, n, s, f, t]
        if self.zero_dc:
            out_real, out_imag = out_real * self.keep_bins, out_imag * self.keep_bins
        return out_real, out_imag
