"""Arquitectura CVAE original del notebook 03. Sin entrenamiento."""
import math
import torch
from torch import nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        gn = math.gcd(8, cout)
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(gn, cout), nn.SiLU(),
            nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(gn, cout), nn.SiLU()
        )
    def forward(self, x):
        return self.net(x)

class CVAEFracturasV2(nn.Module):
    def __init__(self, base=24, z_ch=8):
        super().__init__()
        self.base, self.z_ch = base, z_ch
        self.e0 = ConvBlock(1, base)
        self.e1 = ConvBlock(base, base*2)
        self.e2 = ConvBlock(base*2, base*4)
        self.e3 = ConvBlock(base*4, base*4)
        self.e4 = ConvBlock(base*4, base*8)
        self.prior = nn.Conv2d(base*8, z_ch*2, 1)
        self.posterior = nn.Sequential(
            ConvBlock(2, base//2), nn.MaxPool2d(2),
            ConvBlock(base//2, base), nn.MaxPool2d(2),
            ConvBlock(base, base*2), nn.MaxPool2d(2),
            ConvBlock(base*2, base*2), nn.MaxPool2d(2),
            ConvBlock(base*2, base*4)
        )
        self.post_stats = nn.Conv2d(base*4, z_ch*2, 1)
        self.d4 = ConvBlock(base*8+z_ch, base*8)
        self.d3 = ConvBlock(base*8+base*4, base*4)
        self.d2 = ConvBlock(base*4+base*4, base*4)
        self.d1 = ConvBlock(base*4+base*2, base*2)
        self.d0 = ConvBlock(base*2+base, base)
        self.head = nn.Conv2d(base, 1, 1)

    def encode(self, x):
        e0 = self.e0(x)
        e1 = self.e1(F.max_pool2d(e0, 2))
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        e4 = self.e4(F.max_pool2d(e3, 2))
        return e0, e1, e2, e3, e4

    def decode(self, features, z):
        e0, e1, e2, e3, e4 = features
        h = self.d4(torch.cat((e4, z), dim=1))
        for skip, layer in [(e3, self.d3), (e2, self.d2),
                            (e1, self.d1), (e0, self.d0)]:
            h = F.interpolate(h, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            h = layer(torch.cat((h, skip), dim=1))
        return self.head(h)

    def predict_logits(self, x):
        features = self.encode(x)
        prior_media, _ = self.prior(features[-1]).chunk(2, dim=1)
        return self.decode(features, prior_media)


