import torch
from torch import nn

from ultralytics.nn.modules.conv import Conv


class FSFE(nn.Module):
    """
    FSFE
    Frequency-Selective Feature Enhancement

    流程：

    Spatial Branch
         ↓
    FFT
         ↓
    Frequency Channel Attention
         ↓
    Frequency Enhancement
         ↓
    Spatial Gate
         ↓
    Fusion
         ↓
    Residual
    """

    def __init__(self, c1, c2=None, reduction=4):
        super().__init__()

        c2 = c2 or c1
        hidden = max(c2 // reduction, 8)

        # 通道对齐
        self.proj = nn.Identity() if c1 == c2 else Conv(c1, c2, 1, 1)

        # Spatial Branch
        self.spatial = nn.Sequential(Conv(c2, c2, 3, 1))

        # Frequency Channel Attention
        # GAP -> MLP -> Sigmoid
        self.freq_channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c2, hidden, kernel_size=1, stride=1, padding=0, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, c2, kernel_size=1, stride=1, padding=0, bias=True),
            nn.Sigmoid(),
        )

        # Spatial Gate
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(c2, hidden, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.Sigmoid(),
        )

        # Fusion
        self.fuse = Conv(c2 * 2, c2, 1, 1)

    def forward(self, x):

        dtype = x.dtype

        # ----------------------------------
        # Channel Align
        # ----------------------------------
        x = self.proj(x)

        # ----------------------------------
        # Spatial Branch
        # ----------------------------------
        x_space = self.spatial(x)

        # ----------------------------------
        # FFT Branch
        # ----------------------------------
        with torch.amp.autocast("cuda", enabled=False):
            x_float = x.float()

            x_fft = torch.fft.fft2(x_float, norm="ortho")

            real = x_fft.real
            imag = x_fft.imag

            mag = torch.sqrt(real * real + imag * imag + 1e-6)

        # ----------------------------------
        # Frequency Attention
        # ----------------------------------
        mag_for_attn = mag.to(dtype)

        freq_weight = self.freq_channel_attn(mag_for_attn)

        # ----------------------------------
        # Frequency Enhancement
        # ----------------------------------
        with torch.amp.autocast("cuda", enabled=False):
            freq_weight = freq_weight.float()

            scale = 1.0 + freq_weight

            real_enhanced = real * scale
            imag_enhanced = imag * scale

            x_fft_enhanced = torch.complex(real_enhanced, imag_enhanced)

            x_freq = torch.fft.ifft2(x_fft_enhanced, norm="ortho").real

        x_freq = x_freq.to(dtype)

        # ----------------------------------
        # Spatial Gate
        # ----------------------------------
        gate = self.spatial_gate(x)

        x_freq = x_freq * gate

        # ----------------------------------
        # Fusion
        # ----------------------------------
        out = self.fuse(torch.cat([x_space, x_freq], dim=1))

        # ----------------------------------
        # Residual
        # ----------------------------------
        return x + out
