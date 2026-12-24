from functools import partial
from typing import Any, Callable

import torch
import torch.nn.functional as F
from timm.layers import DropPath
from torch import nn

from .common_utils_mbyolo import LayerNorm2d
from .mamba_yolo import SS2D, LSBlock, RGBlock


# ================= 1. 可学习超小波变换（Superlet DWT）========================
class SuperletDWT(nn.Module):
    """
    超小波变换（可学习参数化小波 / Learnable Superlet Wavelet）

    基于提升方案（Lifting Scheme）的可学习滤波器组：
    - 用 4 组可学习的 2×2 Depthwise 卷积核替代固定的 Haar 核
    - 初始化时逼近标准 Haar 小波，训练中自适应数据分布
    - 输出格式与 Haar DWT 完全一致：(B, 4C, H/2, W/2)

    子带排布：
      [:C]      → LL（低频近似）
      [C:2C]    → LH（水平细节）
      [2C:3C]   → HL（垂直细节）
      [3C:4C]   → HH（对角细节）
    """

    def __init__(self):
        super().__init__()
        # 4 个可学习的 2×2 分析滤波器核（单通道，forward 中复制到所有通道）
        self.register_parameter(
            "w_ll", nn.Parameter(torch.tensor([[[[0.25, 0.25], [0.25, 0.25]]]]))
        )  # 低通
        self.register_parameter(
            "w_lh", nn.Parameter(torch.tensor([[[[0.25, -0.25], [0.25, -0.25]]]]))
        )  # 水平高通
        self.register_parameter(
            "w_hl", nn.Parameter(torch.tensor([[[[0.25, 0.25], [-0.25, -0.25]]]]))
        )  # 垂直高通
        self.register_parameter(
            "w_hh", nn.Parameter(torch.tensor([[[[0.25, -0.25], [-0.25, 0.25]]]]))
        )  # 对角高通

        # 可学习偏置（单通道，共享初始化）
        self.register_parameter("b_ll", nn.Parameter(torch.zeros(1)))
        self.register_parameter("b_lh", nn.Parameter(torch.zeros(1)))
        self.register_parameter("b_hl", nn.Parameter(torch.zeros(1)))
        self.register_parameter("b_hh", nn.Parameter(torch.zeros(1)))

    def forward(self, x):
        _B, C, H, W = x.shape
        # 处理奇数尺寸（与原始 Haar DWT 保持一致）
        pad_h = H % 2
        pad_w = W % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))

        # 将单通道核扩展到所有通道: (1,1,2,2) → (C,1,2,2)
        w_ll = self.w_ll.expand(C, -1, -1, -1)
        w_lh = self.w_lh.expand(C, -1, -1, -1)
        w_hl = self.w_hl.expand(C, -1, -1, -1)
        w_hh = self.w_hh.expand(C, -1, -1, -1)

        # 将单通道偏置扩展到所有通道
        b_ll = self.b_ll.expand(C).contiguous()
        b_lh = self.b_lh.expand(C).contiguous()
        b_hl = self.b_hl.expand(C).contiguous()
        b_hh = self.b_hh.expand(C).contiguous()

        # 深度可分离卷积（groups=C）：每个通道独立应用自己的小波核
        ll = F.conv2d(x, w_ll, b_ll, stride=2, groups=C)
        lh = F.conv2d(x, w_lh, b_lh, stride=2, groups=C)
        hl = F.conv2d(x, w_hl, b_hl, stride=2, groups=C)
        hh = F.conv2d(x, w_hh, b_hh, stride=2, groups=C)

        return torch.cat([ll, lh, hl, hh], dim=1)


# ================= 2. 逆超小波变换（Superlet IDWT）========================
class SuperletIDWT(nn.Module):
    """
    逆超小波变换（可学习参数化逆小波）

    用 4 组可学习的 2×2 转置卷积（合成滤波器）重建原始特征图。
    输入格式与 Haar IDWT 完全一致：(B, 4C, H/2, W/2)
    输出：(B, C, H, W)
    """

    def __init__(self):
        super().__init__()
        # 4 个可学习的 2×2 合成滤波器核
        self.register_parameter("w_ll", nn.Parameter(torch.tensor([[[[0.25, 0.25], [0.25, 0.25]]]])))
        self.register_parameter("w_lh", nn.Parameter(torch.tensor([[[[0.25, -0.25], [0.25, -0.25]]]])))
        self.register_parameter("w_hl", nn.Parameter(torch.tensor([[[[0.25, 0.25], [-0.25, -0.25]]]])))
        self.register_parameter("w_hh", nn.Parameter(torch.tensor([[[[0.25, -0.25], [-0.25, 0.25]]]])))

        self.register_parameter("b_ll", nn.Parameter(torch.zeros(1)))
        self.register_parameter("b_lh", nn.Parameter(torch.zeros(1)))
        self.register_parameter("b_hl", nn.Parameter(torch.zeros(1)))
        self.register_parameter("b_hh", nn.Parameter(torch.zeros(1)))

    def forward(self, x, original_size=None):
        _b, c4, _h, _w = x.shape
        c = c4 // 4

        ll = x[:, :c, :, :]
        lh = x[:, c : 2 * c, :, :]
        hl = x[:, 2 * c : 3 * c, :, :]
        hh = x[:, 3 * c :, :, :]

        # 扩展核与偏置
        w_ll = self.w_ll.expand(c, -1, -1, -1)
        w_lh = self.w_lh.expand(c, -1, -1, -1)
        w_hl = self.w_hl.expand(c, -1, -1, -1)
        w_hh = self.w_hh.expand(c, -1, -1, -1)

        b_ll = self.b_ll.expand(c).contiguous()
        b_lh = self.b_lh.expand(c).contiguous()
        b_hl = self.b_hl.expand(c).contiguous()
        b_hh = self.b_hh.expand(c).contiguous()

        # 转置卷积重建，4 个子带相加融合
        y = (
            F.conv_transpose2d(ll, w_ll, b_ll, stride=2, groups=c)
            + F.conv_transpose2d(lh, w_lh, b_lh, stride=2, groups=c)
            + F.conv_transpose2d(hl, w_hl, b_hl, stride=2, groups=c)
            + F.conv_transpose2d(hh, w_hh, b_hh, stride=2, groups=c)
        )

        # 裁剪回原始尺寸（处理奇数尺寸的 pad）
        if original_size is not None:
            y = y[:, :, : original_size[0], : original_size[1]]
        return y


# ================= 3. SuperletWaveXSSBlock（方案A：超小波版）========================
class SuperletWaveXSSBlock(nn.Module):
    """
    超小波增强 XSSBlock（方案A：高频子带拼接统一处理）

    与 WaveXSSBlock 结构完全一致，仅将 Haar DWT/IDWT 替换为
    可学习的 Superlet 超小波变换。
    """

    def __init__(
        self,
        in_channels: int = 0,
        hidden_dim: int = 0,
        n: int = 1,
        mlp_ratio=4.0,
        drop_path: float = 0,
        norm_layer: Callable[..., nn.Module] = partial(LayerNorm2d, eps=1e-6),
        ssm_d_state: int = 16,
        ssm_ratio=2.0,
        ssm_dt_rank: Any = "auto",
        ssm_act_layer=nn.SiLU,
        ssm_conv: int = 3,
        ssm_conv_bias=True,
        ssm_drop_rate: float = 0,
        forward_type="v2",
        mlp_act_layer=nn.GELU,
        mlp_drop_rate: float = 0.0,
        **kwargs,
    ):
        super().__init__()

        self.in_proj = (
            nn.Sequential(
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.SiLU(),
            )
            if in_channels != hidden_dim
            else nn.Identity()
        )

        self.hidden_dim = hidden_dim

        # 核心改动：Haar DWT/IDWT → 超小波变换
        self.dwt = SuperletDWT()
        self.idwt = SuperletIDWT()

        self.norm_low = norm_layer(hidden_dim)
        self.ss2d_low = SS2D(
            d_model=hidden_dim,
            d_state=ssm_d_state,
            ssm_ratio=ssm_ratio,
            dt_rank=ssm_dt_rank,
            act_layer=ssm_act_layer,
            d_conv=ssm_conv,
            conv_bias=ssm_conv_bias,
            dropout=ssm_drop_rate,
            forward_type=forward_type,
        )

        self.high_proj_in = nn.Conv2d(3 * hidden_dim, hidden_dim, kernel_size=1)
        self.lsblock_high = LSBlock(hidden_dim, hidden_dim)
        self.norm_high = norm_layer(hidden_dim)
        self.high_proj_out = nn.Conv2d(hidden_dim, 3 * hidden_dim, kernel_size=1)

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.mlp_branch = mlp_ratio > 0
        if self.mlp_branch:
            self.norm2 = norm_layer(hidden_dim)
            mlp_hidden_dim = int(hidden_dim * mlp_ratio)
            self.mlp = RGBlock(
                in_features=hidden_dim,
                hidden_features=mlp_hidden_dim,
                act_layer=mlp_act_layer,
                drop=mlp_drop_rate,
            )

    def forward(self, input):
        x = self.in_proj(input)
        identity = x

        # Superlet DWT 解耦
        original_size = x.shape[2:]  # (H, W)
        dwt_out = self.dwt(x)
        c = self.hidden_dim
        ll = dwt_out[:, :c, :, :]
        lh = dwt_out[:, c : 2 * c, :, :]
        hl = dwt_out[:, 2 * c : 3 * c, :, :]
        hh = dwt_out[:, 3 * c :, :, :]

        # 低频增强
        ll_enhanced = self.ss2d_low(self.norm_low(ll))

        # 高频增强
        high_cat = torch.cat([lh, hl, hh], dim=1)
        high_cat = self.high_proj_in(high_cat)
        high_enhanced = self.lsblock_high(self.norm_high(high_cat))
        high_split = self.high_proj_out(high_enhanced)
        lh_enhanced, hl_enhanced, hh_enhanced = torch.chunk(high_split, 3, dim=1)

        # Superlet IDWT 重建
        wavelet_combined = torch.cat([ll_enhanced, lh_enhanced, hl_enhanced, hh_enhanced], dim=1)
        x_wave = self.idwt(wavelet_combined, original_size=original_size)

        # 门控融合
        x = identity + self.drop_path(x_wave)
        if self.mlp_branch:
            x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x
