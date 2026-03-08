import torch
import torch.nn as nn
from typing import List


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet(nn.Module):
    """
    Standard UNet encoder-decoder architecture with skip connections.

    Designed for binary or multi-class segmentation on SAR images.
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 1,
        features: List[int] | None = None,
    ) -> None:
        super().__init__()
        if features is None:
            features = [64, 128, 256, 512]

        # Encoder
        self.downs = nn.ModuleList()
        self.pools = nn.ModuleList()
        in_ch = in_channels
        for feature in features:
            self.downs.append(DoubleConv(in_ch, feature))
            self.pools.append(nn.MaxPool2d(kernel_size=2, stride=2))
            in_ch = feature

        # Bottleneck
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        # Decoder
        self.ups = nn.ModuleList()
        self.up_convs = nn.ModuleList()
        rev_features = features[::-1]
        in_ch = features[-1] * 2
        for feature in rev_features:
            self.ups.append(
                nn.ConvTranspose2d(
                    in_ch,
                    feature,
                    kernel_size=2,
                    stride=2,
                )
            )
            self.up_convs.append(DoubleConv(in_ch, feature))
            in_ch = feature

        # Final segmentation head
        self.head = nn.Conv2d(features[0], num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip_connections: List[torch.Tensor] = []

        for down, pool in zip(self.downs, self.pools):
            x = down(x)
            skip_connections.append(x)
            x = pool(x)

        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]

        for idx in range(len(self.ups)):
            x = self.ups[idx](x)
            skip_connection = skip_connections[idx]

            # Handle odd input sizes by center cropping skip connection if needed
            if x.shape[-2:] != skip_connection.shape[-2:]:
                diff_y = skip_connection.shape[-2] - x.shape[-2]
                diff_x = skip_connection.shape[-1] - x.shape[-1]
                skip_connection = skip_connection[
                    ...,
                    diff_y // 2 : skip_connection.shape[-2] - diff_y // 2,
                    diff_x // 2 : skip_connection.shape[-1] - diff_x // 2,
                ]

            x = torch.cat([skip_connection, x], dim=1)
            x = self.up_convs[idx](x)

        x = self.head(x)
        return x


def build_unet(
    in_channels: int = 1,
    num_classes: int = 1,
    base_features: int = 64,
) -> UNet:
    """
    Helper to construct a UNet with a configurable base width.
    """
    features = [base_features, base_features * 2, base_features * 4, base_features * 8]
    return UNet(in_channels=in_channels, num_classes=num_classes, features=features)


if __name__ == "__main__":
    # Quick sanity check
    model = build_unet(in_channels=1, num_classes=1)
    x = torch.randn(1, 1, 256, 256)
    with torch.no_grad():
        y = model(x)
    print("Input shape:", x.shape)
    print("Output shape:", y.shape)

