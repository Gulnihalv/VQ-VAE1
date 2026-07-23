import torch
import torch.nn as nn

class VQCompressionModel(nn.Module):
    def __init__(self, encoder, vq, decoder, entropy_model):
        super().__init__()
        self.encoder = encoder
        
        # Kodlayıcı çıktısının kanal sayısını, VQ katmanının beklediği gömme (embedding) boyutuna dönüştürür.
        self.pre_vq = nn.Conv2d(encoder.output_channels, vq.embedding_dim, kernel_size=1)
        # Asıl vektör kuantizasyon işlemini gerçekleştiren katmandır.
        self.vq = vq
        # Kuantize edilmiş vektörlerin kanal sayısını, kod çözücünün beklediği gizli (latent) kanal boyutuna dönüştürür.
        self.post_vq = nn.Conv2d(vq.embedding_dim, decoder.latent_channels, kernel_size=1)
        
        self.decoder = decoder
        # Sıkıştırılmış temsilin (indekslerin) bit hızını (rate) tahmin etmek ve bu hızı kayıp fonksiyonunda kullanmak için kullanılır.
        self.entropy_model = entropy_model
        
    def forward(self, x):
        # Encoder
        z = self.encoder(x)
        
        # VQ
        z = self.pre_vq(z)
        z_q, indices, vq_loss = self.vq(z)
        z_q = self.post_vq(z_q)
        
        # Decoder (skip features olmadan)
        recon = self.decoder(z_q)
        
        # Entropi modeli
        logits = self.entropy_model(indices)
        
        return recon, indices, logits, vq_loss

    def encode(self, x):
        """Sıkıştırma için: Görüntüyü indekslere dönüştürür."""
        z = self.encoder(x)
        z = self.pre_vq(z)
        _, indices, _ = self.vq(z)
        return indices, z.shape[2:] # Mekansal boyutları da döndür
        
    def decode(self, indices, spatial_shape):
        """Açma için: İndeksleri görüntüye dönüştürür."""
        # Mekansal boyutları kullanarak, indeksleri kuantize edilmiş vektörlere dönüştürür.
        # Bu, VQ katmanının lookup_indices fonksiyonunu kullanarak yapılır.
        h, w = spatial_shape
        # İndeksleri kullanarak kuantize edilmiş vektörleri alır.
        z_q = self.vq.lookup_indices(indices, (indices.size(0), h, w))
        # Kuantize edilmiş vektörleri, kod çözücünün beklediği boyuta dönüştürür.
        z_q = self.post_vq(z_q)
        # Kuantize edilmiş vektörleri kod çözücüden geçirir.
        recon = self.decoder(z_q)
        return recon