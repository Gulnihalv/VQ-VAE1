import torch.nn as nn
from utils.helper_models import ResidualBlock

# Bu sınıf, bir görüntüyü sıkıştırmak için kullanılan kodlayıcı (encoder) modelini tanımlar.
class Encoder(nn.Module):
    def __init__(self, in_channels=3, latent_channels=128, num_layers=4, downsampling_rate=8):
        super().__init__()

        self.downsampling_rate = downsampling_rate
        # Gerekli alt-örnekleme (downsampling) katman sayısı
        ds_num_layers = 3 if downsampling_rate == 8 else 4
        
        # Başlangıç katmanı
        base_channels = 32
        self.initial = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(True)
        )
        
        # Alt-örnekleme katmanları
        self.downsample_layers = nn.ModuleList()
        in_ch = base_channels
        for i in range(ds_num_layers):
            out_ch = min(in_ch * 2, latent_channels)
            self.downsample_layers.append(
                nn.Sequential(
                    ResidualBlock(in_ch),
                    nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(True)
                )
            )
            in_ch = out_ch
            
        # Kalan katmanlar (boyut değiştirmeyen)
        self.extra_layers = nn.ModuleList()
        for _ in range(max(0, num_layers - ds_num_layers)):
            self.extra_layers.append(ResidualBlock(latent_channels))
            
        self.output_channels = latent_channels # Decoder için kolay erişim

    def forward(self, x):
        """Görüntüyü sıkıştırmak için kodlayıcıyı çalıştırır."""
        # Başlangıç katmanından geçir
        x = self.initial(x)
        
        # Alt-örnekleme katmanlarından geçir
        for layer in self.downsample_layers:
            x = layer(x)
            
        # Kalan katmanlardan geçir    
        for layer in self.extra_layers:
            x = layer(x)
            
        return x