import torch
import torch.nn.functional as F
from torch import nn


# ==================== 自包含的超小波变换 ====================
class SuperletDWT(nn.Module):
    """可学习超小波变换（Haar初始化）"""

    def __init__(self):
        super().__init__()
        self.register_parameter("w_ll", nn.Parameter(torch.tensor([[[[0.25, 0.25], [0.25, 0.25]]]])))
        self.register_parameter("w_lh", nn.Parameter(torch.tensor([[[[0.25, -0.25], [0.25, -0.25]]]])))
        self.register_parameter("w_hl", nn.Parameter(torch.tensor([[[[0.25, 0.25], [-0.25, -0.25]]]])))
        self.register_parameter("w_hh", nn.Parameter(torch.tensor([[[[0.25, -0.25], [-0.25, 0.25]]]])))
        self.register_parameter("b_ll", nn.Parameter(torch.zeros(1)))
        self.register_parameter("b_lh", nn.Parameter(torch.zeros(1)))
        self.register_parameter("b_hl", nn.Parameter(torch.zeros(1)))
        self.register_parameter("b_hh", nn.Parameter(torch.zeros(1)))

    def forward(self, x):
        _B, C, H, W = x.shape
        pad_h, pad_w = H % 2, W % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        w_ll = self.w_ll.expand(C, -1, -1, -1)
        w_lh = self.w_lh.expand(C, -1, -1, -1)
        w_hl = self.w_hl.expand(C, -1, -1, -1)
        w_hh = self.w_hh.expand(C, -1, -1, -1)
        b_ll = self.b_ll.expand(C).contiguous()
        b_lh = self.b_lh.expand(C).contiguous()
        b_hl = self.b_hl.expand(C).contiguous()
        b_hh = self.b_hh.expand(C).contiguous()
        ll = F.conv2d(x, w_ll, b_ll, stride=2, groups=C)
        lh = F.conv2d(x, w_lh, b_lh, stride=2, groups=C)
        hl = F.conv2d(x, w_hl, b_hl, stride=2, groups=C)
        hh = F.conv2d(x, w_hh, b_hh, stride=2, groups=C)
        return torch.cat([ll, lh, hl, hh], dim=1)


# ==================== 超小波通道注意力 ====================
class WaveletChannelAttention(nn.Module):
    """
    超小波引导的通道注意力
    LL（低频）→ 全局语义注意力
    High（高频融合）→ 边缘细节注意力
    两者自适应融合
    """

    def __init__(self, channels, reduction=16):
        super().__init__()
        # 低频分支（全局语义）
        self.ll_pool = nn.AdaptiveAvgPool2d(1)
        self.ll_fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
        )
        # 高频分支（边缘细节）
        self.high_pool = nn.AdaptiveAvgPool2d(1)
        self.high_fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
        )
        # 自适应融合权重
        self.alpha = nn.Parameter(torch.ones(1))
        self.beta = nn.Parameter(torch.ones(1))
        self.sigmoid = nn.Sigmoid()

    def forward(self, ll, lh, hl, hh):
        # 低频注意力
        ll_attn = self.ll_fc(self.ll_pool(ll))
        # 高频注意力：三个高频子带取绝对值后平均
        high = (lh.abs() + hl.abs() + hh.abs()) / 3.0
        high_attn = self.high_fc(self.high_pool(high))
        # 自适应融合
        return self.sigmoid(self.alpha * ll_attn + self.beta * high_attn)


# ==================== 超小波空间注意力 ====================
class WaveletSpatialAttention(nn.Module):
    """
    超小波引导的空间注意力
    用 LH/HL/HH 三个高频子带生成边缘感知的空间注意力图
    """

    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(3, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, lh, hl, hh, size):
        # 每个高频子带取绝对值后做通道平均 → [B, 1, H/2, W/2]
        lh_map = lh.abs().mean(dim=1, keepdim=True)
        hl_map = hl.abs().mean(dim=1, keepdim=True)
        hh_map = hh.abs().mean(dim=1, keepdim=True)
        # 拼接 → [B, 3, H/2, W/2]
        edge_maps = torch.cat([lh_map, hl_map, hh_map], dim=1)
        # 上采样到目标尺寸
        edge_maps = F.interpolate(edge_maps, size=size, mode="bilinear", align_corners=False)
        # 卷积 + Sigmoid → [B, 1, H, W]
        return self.sigmoid(self.conv(edge_maps))


# ==================== WAtt ====================
class WAtt(nn.Module):
    """
    WAtt (Wavelet Attention)
    完全由 Superlet 驱动的注意力机制

    通道注意力：LL（低频） + 高频融合 → 自适应融合
    空间注意力：LH/HL/HH 高频子带 → 边缘感知
    """

    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        self.channels = channels

        # 超小波分解
        self.dwt = SuperletDWT()

        # 超小波通道注意力
        self.channel_attn = WaveletChannelAttention(channels, reduction)

        # 超小波空间注意力
        self.spatial_attn = WaveletSpatialAttention(kernel_size)

    def forward(self, x):
        _B, C, H, W = x.shape

        # 1. 超小波分解
        dwt_out = self.dwt(x)
        ll = dwt_out[:, :C, :, :]
        lh = dwt_out[:, C : 2 * C, :, :]
        hl = dwt_out[:, 2 * C : 3 * C, :, :]
        hh = dwt_out[:, 3 * C :, :, :]

        # 2. 超小波通道注意力
        ca = self.channel_attn(ll, lh, hl, hh)
        x = x * ca

        # 3. 超小波空间注意力
        sa = self.spatial_attn(lh, hl, hh, size=(H, W))
        x = x * sa

        return x


# ==================== WAttBlock ====================
class WAttBlock(nn.Module):
    """
    WAttBlock: 替代 CBAMBottleneck
    结构：cv1 → cv2 → WAtt → 残差连接
    """

    def __init__(self, c1, c2, kernel_size=3, shortcut=True, g=1, e=0.5, ratio=16, **kwargs):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = nn.Conv2d(c1, c_, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_)
        self.cv2 = nn.Conv2d(c_, c2, 3, 1, groups=g, bias=False)
        self.bn2 = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()
        self.watt = WAtt(c2, ratio)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        identity = x
        x = self.act(self.bn1(self.cv1(x)))
        x = self.act(self.bn2(self.cv2(x)))
        x = self.watt(x)
        if self.add:
            if x.shape != identity.shape:
                x = F.interpolate(x, size=identity.shape[2:], mode="bilinear", align_corners=False)
            x = x + identity
        return x
