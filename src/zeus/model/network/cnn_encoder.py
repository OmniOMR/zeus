"""The `cnn` encoder: residual convolutions, then bidirectional LSTMs."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .recurrent import BiLSTMSumBlock, lengths_to_mask


class ResNetConvBlock(nn.Module):
    """A residual block of two 3x3 convolutions, optionally halving the resolution."""

    def __init__(self, in_channels: int, out_channels: int, downsample: bool = False):
        super().__init__()
        stride = 2 if downsample else 1
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.residual: nn.Module
        if downsample or in_channels != out_channels:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.residual = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.residual(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + residual)


class CnnEncoder(nn.Module):
    """Reduces a grayscale image to a sequence of feature vectors, one per
    `timestep_width` pixels of its width.

    Each of the `cnn_stages` halves the resolution; the columns of the result
    are flattened (height times channels), grouped into timesteps and read by
    bidirectional LSTMs, all but the first of them residual.
    """

    def __init__(
        self,
        dim: int,
        cnn_dim: int,
        cnn_stages: int,
        cnn_resblocks: int,
        height: int,
        timestep_width: int,
        rnn_layers: int,
        dropout: float,
    ):
        super().__init__()
        self.dim = dim
        self.cnn_stages = cnn_stages
        self.timestep_width = timestep_width

        self.remaining = timestep_width // (2**cnn_stages)
        if self.remaining < 1:
            raise ValueError(
                f"Inconsistent settings of timestep width ({timestep_width}) and "
                + f"cnn stages ({cnn_stages}): the width must be at least {2**cnn_stages}."
            )

        layers: list[nn.Module] = [nn.Conv2d(1, cnn_dim, 3, stride=1, padding=1, bias=False)]
        channels = cnn_dim
        for stage in range(cnn_stages):
            out_channels = min(dim, cnn_dim * (2**stage))
            layers.append(ResNetConvBlock(channels, out_channels, downsample=True))
            for _ in range(cnn_resblocks - 1):
                layers.append(ResNetConvBlock(out_channels, out_channels, downsample=False))
            channels = out_channels
        self.conv = nn.Sequential(*layers)
        self.pre_rnn_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        reduced_height = height
        for _ in range(cnn_stages):
            reduced_height = (reduced_height - 1) // 2 + 1
        rnn_input_size = channels * reduced_height * self.remaining

        self.rnn = nn.ModuleList(
            BiLSTMSumBlock(
                in_dim=rnn_input_size if layer == 0 else dim,
                out_dim=dim,
                dropout=dropout,
                residual=layer > 0,
            )
            for layer in range(rnn_layers)
        )

    def output_lengths(self, widths: torch.Tensor) -> torch.Tensor:
        """Number of encoder timesteps produced from images of the given unpadded widths."""
        lengths = widths
        for _ in range(self.cnn_stages):
            lengths = (lengths - 1) // 2 + 1  # 3x3 conv, stride 2, padding 1
        return (lengths + self.remaining - 1) // self.remaining

    def forward(
        self, images: torch.Tensor, widths: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        :param images: (B, 1, H, W) grayscale images in [0, 1], padded with white.
        :param widths: (B,) unpadded image widths, preferably on the CPU.
        :returns: (B, T, dim) encoder outputs and the (B, T) mask of valid timesteps.
        """
        features = self.conv(images)  # (B, C, H', W')
        batch, channels, height, width = features.shape
        features = features.permute(0, 3, 2, 1).reshape(batch, width, height * channels)

        if self.remaining > 1:
            pad = (-width) % self.remaining
            if pad > 0:
                features = F.pad(features, (0, 0, 0, pad))
                width = features.shape[1]
            features = features.reshape(
                batch, width // self.remaining, height * channels * self.remaining
            )

        out = self.pre_rnn_dropout(features)
        steps = self.output_lengths(widths) if widths is not None else None
        for layer in self.rnn:
            out = layer(out, steps)

        mask = lengths_to_mask(steps, out.shape[1], out.device) if steps is not None else None
        return out, mask
