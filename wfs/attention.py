from __future__ import annotations

import copy
import math

import torch
from torch import nn

from .fsfe import FSFE


class ECAGate(nn.Module):
    """ECA channel weights from spatial average pooling and channel Conv1d."""

    def __init__(self, channels: int, gamma: float = 2.0, bias: float = 1.0):
        super().__init__()
        kernel = int(abs((math.log2(channels) + bias) / gamma))
        kernel = max(kernel if kernel % 2 else kernel + 1, 1)
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel, padding=kernel // 2, bias=False)
        self.kernel_size = kernel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        descriptor = x.mean(dim=(-2, -1)).unsqueeze(1)
        return self.conv(descriptor).sigmoid().squeeze(1).unsqueeze(-1).unsqueeze(-1)


class StandardSE(nn.Module):
    """Standard spatial-GAP SE: multiply the input by SE channel weights."""

    def __init__(self, original: FSFE):
        super().__init__()
        _require_identity_projection(original)
        # Standard SE has GAP -> bottleneck -> ReLU -> sigmoid (no BN).
        # Copy the original two bottleneck convolutions for a fair start.
        convs = [layer for layer in original.freq_channel_attn if isinstance(layer, nn.Conv2d)]
        if len(convs) != 2:
            raise ValueError("FSFE channel attention must contain two Conv2d layers")
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            copy.deepcopy(convs[0]),
            nn.ReLU(inplace=True),
            copy.deepcopy(convs[1]),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.attention(x)


class StandardECA(nn.Module):
    """Standard spatial-GAP ECA: multiply the input by ECA channel weights."""

    def __init__(self, original: FSFE):
        super().__init__()
        _require_identity_projection(original)
        channels = original.spatial[0].conv.in_channels
        self.attention = ECAGate(channels)
        _match_device_dtype(self.attention, original)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.attention(x)


def _require_identity_projection(original: FSFE) -> None:
    if not isinstance(original.proj, nn.Identity):
        raise TypeError("Standard SE/ECA replacement requires equal input and output channels")


def _match_device_dtype(module: nn.Module, reference: nn.Module) -> None:
    parameter = next(reference.parameters())
    module.to(device=parameter.device, dtype=parameter.dtype)


def restore_paper_fsfe(model: nn.Module) -> nn.Module:
    """Restore the FSFE attention structure found in the archived WFS weight.

    The base constructor uses ReLU. This restores the BN and SiLU layers saved in
    the paper checkpoint. Reuse the freshly initialized convolutions; no
    trained checkpoint weights are copied into the model.
    """
    matches = [layer for layer in model.model if isinstance(layer, FSFE)]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one FSFE layer, found {len(matches)}")
    block = matches[0]
    attn = block.freq_channel_attn
    types = tuple(type(layer) for layer in attn)
    expected_current = (nn.AdaptiveAvgPool2d, nn.Conv2d, nn.ReLU, nn.Conv2d, nn.Sigmoid)
    expected_archived = (
        nn.AdaptiveAvgPool2d,
        nn.Conv2d,
        nn.BatchNorm2d,
        nn.SiLU,
        nn.Conv2d,
        nn.Sigmoid,
    )
    if types == expected_archived:
        return model
    if types != expected_current:
        raise ValueError(f"Unexpected FSFE channel-attention structure: {types}")
    hidden = attn[1].out_channels
    bn = nn.BatchNorm2d(hidden, eps=0.001, momentum=0.03)
    _match_device_dtype(bn, block)
    block.freq_channel_attn = nn.Sequential(
        attn[0], attn[1], bn, nn.SiLU(inplace=True), attn[3], attn[4]
    )
    block.np = sum(p.numel() for p in block.parameters())
    return model


def replace_fsfe(model: nn.Module, variant: str) -> nn.Module:
    """Replace the unique FSFE layer without modifying any other model layer."""
    allowed = {"fsfe", "se", "eca"}
    if variant not in allowed:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {sorted(allowed)}")
    indices = [i for i, layer in enumerate(model.model) if isinstance(layer, FSFE)]
    if len(indices) != 1:
        raise ValueError(f"Expected exactly one FSFE layer, found indices {indices}")
    idx = indices[0]
    original = model.model[idx]
    if original.f != -1:
        raise ValueError(f"Unexpected FSFE input routing: {original.f!r}")
    if variant == "fsfe":
        return model
    # ECA initializes an additional convolution. Isolate its RNG consumption
    # so the subsequent dataloader and augmentation RNG state is the same.
    device = next(original.parameters()).device
    devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    with torch.random.fork_rng(devices=devices):
        if variant == "se":
            replacement = StandardSE(original)
        elif variant == "eca":
            replacement = StandardECA(original)

    replacement.i = original.i
    replacement.f = original.f
    replacement.type = f"{replacement.__class__.__module__}.{replacement.__class__.__name__}"
    replacement.np = sum(p.numel() for p in replacement.parameters())
    replacement.train(original.training)
    model.model[idx] = replacement
    return model


class SpatialMagnitude(FSFE):
    """Matched control using spatial magnitude, identical to the fixed-weight test."""

    def forward(self, x):
        x = self.proj(x)
        spatial = self.spatial(x)
        mag = (x.float().square() + 1e-6).sqrt().to(x.dtype)
        y = x * (1 + self.freq_channel_attn(mag))
        return x + self.fuse(torch.cat([spatial, y * self.spatial_gate(x)], 1))
