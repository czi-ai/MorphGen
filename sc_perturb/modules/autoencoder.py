from typing import Tuple

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        padding: int,
    ):
        super(ResidualBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.relu(self.conv(x))


class ConvEncoderLayer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        padding: int,
    ):
        super(ConvEncoderLayer, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.residual = ResidualBlock(out_channels, out_channels, 3, 1, 1)
        self.relu = nn.ReLU()
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.relu(self.residual(self.conv(x))))


class Encoder(nn.Module):
    def __init__(self, num_layers: int, start_channel: int, img_size: Tuple[int, int]):
        super(Encoder, self).__init__()
        self.img_size = img_size
        num_channels = [start_channel for i in range(num_layers)]
        self.encoder = nn.Sequential(
            *(
                ConvEncoderLayer(
                    in_channels=num_channels[i - 1] if i > 0 else 3,
                    out_channels=num_channels[i],
                    kernel_size=4,
                    stride=2,
                    padding=1,
                )
                for i in range(num_layers)
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class ResidualBlockTranspose(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        padding: int,
    ):
        super(ResidualBlockTranspose, self).__init__()
        self.convT = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, stride, padding
        )
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.relu(self.convT(x))


class ConvDecoderLayer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        padding: int,
    ):
        super(ConvDecoderLayer, self).__init__()
        self.convT = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, stride, padding
        )
        self.residual = ResidualBlockTranspose(out_channels, out_channels, 3, 1, 1)
        self.relu = nn.ReLU()
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.relu(self.residual(self.convT(x))))


class Decoder(nn.Module):
    def __init__(self, num_layers: int, start_channel: int, img_size: Tuple[int, int]):
        super(Decoder, self).__init__()
        num_channels = [start_channel for i in range(num_layers)]
        self.decoder = nn.Sequential(
            *(
                ConvDecoderLayer(
                    in_channels=num_channels[-i - 1],
                    out_channels=(
                        num_channels[-i - 2] if i < num_layers - 1 else img_size[0]
                    ),
                    kernel_size=4,
                    stride=2,
                    padding=1,
                )
                for i in range(num_layers)
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(x)


class MolAutoencoder(nn.Module):
    def __init__(self, start_channel: int, num_layers: int, img_size: Tuple[int, int]):
        super(MolAutoencoder, self).__init__()
        self.encoder = Encoder(
            num_layers=num_layers,
            start_channel=start_channel,
            img_size=img_size,
        )
        self.decoder = Decoder(
            num_layers=num_layers,
            start_channel=start_channel,
            img_size=img_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return z.view(z.size(0), -1)
