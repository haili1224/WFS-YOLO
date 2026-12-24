"""Remove the low-frequency SSM or the entire low-frequency synthesis path."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .superwave_mamba import SuperletWaveXSSBlock


class HighBands(nn.Module):
    """The original learnable LH/HL/HH analysis and synthesis filters."""

    def __init__(self, original):
        super().__init__()
        for band in ("lh", "hl", "hh"):
            for prefix in ("w", "b"):
                setattr(self, f"{prefix}_{band}", getattr(original, f"{prefix}_{band}"))

    def analysis(self, x):
        c, h, w = x.shape[1:]
        if h % 2 or w % 2:
            x = F.pad(x, (0, w % 2, 0, h % 2))
        return torch.cat(
            [
                F.conv2d(
                    x,
                    getattr(self, f"w_{b}").expand(c, -1, -1, -1),
                    getattr(self, f"b_{b}").expand(c).contiguous(),
                    stride=2,
                    groups=c,
                )
                for b in ("lh", "hl", "hh")
            ],
            dim=1,
        )

    def synthesis(self, high, original_size):
        c = high.shape[1] // 3
        components = [
            F.conv_transpose2d(
                part,
                getattr(self, f"w_{b}").expand(c, -1, -1, -1),
                getattr(self, f"b_{b}").expand(c).contiguous(),
                stride=2,
                groups=c,
            )
            for part, b in zip(high.chunk(3, dim=1), ("lh", "hl", "hh"))
        ]
        return sum(components)[:, :, : original_size[0], : original_size[1]]


class WDXSSAblation(nn.Module):
    def __init__(self, original: SuperletWaveXSSBlock, variant: str):
        super().__init__()
        if type(original) is not SuperletWaveXSSBlock or variant not in ("no_ssm", "hf_only"):
            raise ValueError("Unexpected WD-XSS block or ablation variant")
        self.variant = variant
        self.hidden_dim = original.hidden_dim
        self.mlp_branch = original.mlp_branch
        for name in (
            "in_proj",
            "high_proj_in",
            "lsblock_high",
            "norm_high",
            "high_proj_out",
            "drop_path",
        ):
            setattr(self, name, getattr(original, name))
        if self.mlp_branch:
            self.norm2, self.mlp = original.norm2, original.mlp
        if variant == "no_ssm":
            self.dwt, self.idwt = original.dwt, original.idwt
        else:
            self.dwt, self.idwt = HighBands(original.dwt), HighBands(original.idwt)

    def forward(self, input):
        x = self.in_proj(input)
        size = x.shape[2:]
        if self.variant == "no_ssm":
            ll, high = self.dwt(x).split([self.hidden_dim, 3 * self.hidden_dim], dim=1)
        else:
            high = self.dwt.analysis(x)
        high = self.high_proj_out(self.lsblock_high(self.norm_high(self.high_proj_in(high))))
        if self.variant == "no_ssm":
            wave = self.idwt(torch.cat((ll, high), dim=1), original_size=size)
        else:
            wave = self.idwt.synthesis(high, size)
        x = x + self.drop_path(wave)
        if self.mlp_branch:
            x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


def replace_wd_xss(model, variant):
    indices = [i for i, layer in enumerate(model.model) if type(layer) is SuperletWaveXSSBlock]
    if len(indices) != 1:
        raise ValueError(f"Expected exactly one WD-XSS block, found {indices}")
    idx = indices[0]
    original = model.model[idx]
    replacement = WDXSSAblation(original, variant)
    for name in ("i", "f", "type"):
        setattr(replacement, name, getattr(original, name))
    replacement.type = f"WDXSSAblation.{variant}"
    replacement.np = sum(p.numel() for p in replacement.parameters())
    model.model[idx] = replacement
    return model
