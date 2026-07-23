import torch.nn as nn

# Bu modül, bir görüntüyü sıkıştırmak için kullanılan artık blok (residual block) modelini tanımlar.
class ResidualBlock(nn.Module):
    """
    Basit bir artık blok (Residual Block).
    Conv -> BatchNorm -> ReLU -> Conv -> BatchNorm
    """
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels)
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        # Artık bağlantı (residual connection)
        return self.activation(x + self.block(x))