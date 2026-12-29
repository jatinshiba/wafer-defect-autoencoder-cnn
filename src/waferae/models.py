"""Denoising convolutional autoencoder and the CNN classifier that reuses its encoder."""
from __future__ import annotations

import torch
from torch import nn


class DoubleConv(nn.Module):
    """The 'double-layer' block: (Conv -> BatchNorm -> ReLU) x 2 -> MaxPool -> SpatialDropout2D."""

    def __init__(self, cin, cout, kernel=3, drop=0.1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, kernel, padding=kernel // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(drop),  # drops whole feature maps, not single pixels
        )

    def forward(self, x):
        return self.body(x)


class Encoder(nn.Module):
    """3 x S x S wafer image -> latent vector. Four blocks, so S must be a multiple of 16."""

    def __init__(self, size=64, width=24, latent=128, kernel=3, drop=0.1, cin=3):
        super().__init__()
        if size % 16:
            raise ValueError("size must be a multiple of 16")
        ch = [cin, width, width * 2, width * 4, width * 8]
        self.blocks = nn.Sequential(*[DoubleConv(ch[i], ch[i + 1], kernel if i == 0 else 3, drop) for i in range(4)])
        self.pool = nn.AdaptiveAvgPool2d(4)  # no-op at 64 px; keeps the head the same size at 224 px
        self.fc = nn.Linear(ch[-1] * 16, latent)

    def features(self, x):
        return self.blocks(x)

    def forward(self, x):
        return self.fc(self.pool(self.blocks(x)).flatten(1))


class Decoder(nn.Module):
    """Latent vector -> one logit per pixel: how likely the die there has failed."""

    def __init__(self, size=64, width=24, latent=128):
        super().__init__()
        self.start, self.c0 = size // 16, width * 8
        self.fc = nn.Linear(latent, self.c0 * self.start ** 2)
        ch = [width * 8, width * 4, width * 2, width, width]
        layers = []
        for i in range(4):
            layers += [nn.Upsample(scale_factor=2, mode="nearest"),
                       nn.Conv2d(ch[i], ch[i + 1], 3, padding=1, bias=False), nn.BatchNorm2d(ch[i + 1]), nn.ReLU(True)]
        self.body = nn.Sequential(*layers, nn.Conv2d(ch[-1], 1, 3, padding=1))

    def forward(self, z):
        return self.body(self.fc(z).view(-1, self.c0, self.start, self.start))


class AutoEncoder(nn.Module):
    def __init__(self, size=64, width=24, latent=128, kernel=3, drop=0.0):
        super().__init__()
        self.encoder = Encoder(size, width, latent, kernel, drop)
        self.decoder = Decoder(size, width, latent)

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z

    @torch.no_grad()
    def clean(self, x):
        """Denoised wafer image. The area without dies is set exactly to 'no die'."""
        p = torch.sigmoid(self(x)[0].float())
        die = 1 - x[:, :1]
        return torch.cat([x[:, :1], die * (1 - p), die * p], 1)


def masked_bce(logit, clean, fail_weight=3.0):
    """Reconstruction loss on real dies only: the corners outside the wafer carry no information."""
    die = 1 - clean[:, :1]
    target = clean[:, 2:3]
    loss = nn.functional.binary_cross_entropy_with_logits(logit.float(), target, reduction="none")
    weight = die * (1 + (fail_weight - 1) * target)
    return (loss * weight).sum() / weight.sum().clamp_min(1)


class WaferClassifier(nn.Module):
    """Encoder -> latent -> class scores. With pretrained weights this is the AutoEncoder-CNN."""

    def __init__(self, n_classes=8, size=64, width=24, latent=128, kernel=3, drop=0.1, head_drop=0.3):
        super().__init__()
        self.encoder = Encoder(size, width, latent, kernel, drop)
        self.head = nn.Sequential(nn.BatchNorm1d(latent), nn.ReLU(), nn.Dropout(head_drop), nn.Linear(latent, n_classes))

    def forward(self, x):
        return self.head(self.encoder(x))

    def load_encoder(self, state):
        self.encoder.load_state_dict(state)
        return self


def n_params(m):
    return sum(p.numel() for p in m.parameters())
