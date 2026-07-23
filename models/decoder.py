import torch.nn as nn
from utils.helper_models import ResidualBlock

# Bu sınıf, bir görüntüyü sıkıştırmak için kullanılan kod çözücü (decoder) modelini tanımlar.
class Decoder(nn.Module):
    def __init__(self, out_channels=3, latent_channels=128, num_layers=4, downsampling_rate=8):
        super().__init__()
        
        # Girdi parametreleri
        self.latent_channels = latent_channels

        # Gerekli üst-örnekleme (upsampling) katman sayısı
        us_num_layers = 3 if downsampling_rate == 8 else 4
        
        # Üst-örnekleme katmanları
        self.upsample_layers = nn.ModuleList()
        in_ch = latent_channels
        for i in range(us_num_layers):
            out_ch = max(in_ch // 2, 32)
            self.upsample_layers.append(
                nn.Sequential(
                    ResidualBlock(in_ch),
                    nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(True)
                )
            )
            in_ch = out_ch
            
        # Kalan katmanlar (boyut değiştirmeyen)
        self.extra_layers = nn.ModuleList()
        for _ in range(max(0, num_layers - us_num_layers)):
            self.extra_layers.append(ResidualBlock(in_ch))

        # Son çıktı katmanı
        self.final = nn.Sequential(
            nn.Conv2d(in_ch, out_channels, kernel_size=3, padding=1),
            nn.Sigmoid() # Görüntü piksellerini [0, 1] aralığına sıkıştır
        )

    def forward(self, z):
        """Kuantize edilmiş vektörleri görüntüye dönüştürmek için kod çözücüyü çalıştırır."""
        # Üst-örnekleme katmanlarından geçir
        for layer in self.upsample_layers:
            z = layer(z)

        # Kalan katmanlardan geçir    
        for layer in self.extra_layers:
            z = layer(z)

        # Son çıktı katmanından geçir    
        out = self.final(z)
        return out