from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv1d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation=1, groups=1, bias=False):
        super().__init__()
        self.left = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_ch, out_ch, kernel_size,
            padding=0, dilation=dilation,
            groups=groups, bias=bias
        )

    def forward(self, x):
        if self.left:
            x = F.pad(x, (self.left, 0))
        return self.conv(x)


class DepthwiseTemporalBlock(nn.Module):
    def __init__(self, channels=64, dilation=1, dropout=0.08):
        super().__init__()
        self.dw = CausalConv1d(
            channels, channels, 5,
            dilation=dilation,
            groups=channels,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(channels)
        self.pw = nn.Conv1d(channels, channels, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        r = x
        x = self.dw(x)
        x = F.silu(self.bn1(x))
        x = self.pw(x)
        x = self.bn2(x)
        x = self.drop(x)
        return F.silu(x + r)


class CrescendoCTC5(nn.Module):
    """
    Tiny causal acoustic model.
    Output symbols:
      0 = blank
      1..5 = ordered latent Crescendo states K1..K5
    """
    def __init__(self, n_mels=24, channels=64, dropout=0.08):
        super().__init__()
        self.stem = nn.Sequential(
            CausalConv1d(n_mels, channels, 5, dilation=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            DepthwiseTemporalBlock(channels, 1, dropout),
            DepthwiseTemporalBlock(channels, 2, dropout),
            DepthwiseTemporalBlock(channels, 4, dropout),
            DepthwiseTemporalBlock(channels, 8, dropout),
        )
        self.head = nn.Conv1d(channels, 6, 1)

    def forward(self, x):
        # x: [B, T, M]
        x = x.transpose(1, 2)
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        return x.transpose(1, 2)  # [B, T, 6]


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())
