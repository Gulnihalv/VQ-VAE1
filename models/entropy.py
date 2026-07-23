import torch
import torch.nn as nn
import torch.nn.functional as F

# Bu sınıf, bir Transformer modeli kullanarak bir dizideki her elemanın olasılığını tahmin eder.
class EntropyModel(nn.Module):
    def __init__(self, num_embeddings=512, num_layers=2, hidden_dim=256, num_heads=4):
        super().__init__()
        # Girdi indekslerini (token) yoğun vektörlere dönüştüren katman.
        self.token_emb = nn.Embedding(num_embeddings, hidden_dim)
        # Dizideki elemanlar arası ilişkileri öğrenen Transformer katmanı.
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        # Transformer çıktısını, her bir token için ham skora (logit) dönüştüren katman.
        self.to_logits = nn.Linear(hidden_dim, num_embeddings)

    # Modelin ana çalışma akışı (ileri besleme).
    def forward(self, indices):
        # indices: (Batch, Dizi Uzunluğu)
        x = self.token_emb(indices)  # İndeksleri vektörlere çevir.
        
        # Transformer'ın beklediği (Dizi, Batch, Boyut) formatına getir.
        x = x.permute(1,0,2)
        t_out = self.transformer(x) # Diziyi Transformer ile işle.
        logits = self.to_logits(t_out)  # Ham skorları (logit) hesapla.
        
        # Çıktıyı tekrar (Batch, Dizi, Boyut) formatına döndür.
        logits = logits.permute(1,0,2)
        return logits
    
    # Model çıktısından olasılıkları hesaplayan yardımcı fonksiyon.
    def get_probabilities(self, indices):
        """İndeksler için olasılık dağılımlarını hesapla"""
        # Gradyan hesaplamayı kapatarak çıkarım işlemini hızlandır.
        with torch.no_grad():
            logits = self.forward(indices) # Modelden ham skorları al.
            probs = F.softmax(logits, dim=-1) # Skorları olasılıklara dönüştür.
        return probs