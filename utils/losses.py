import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.models import VGG19_Weights

class PerceptualLoss(nn.Module):
    def __init__(self, device):
        super().__init__()
        vgg = models.vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features.to(device).eval()
        for param in vgg.parameters():
            param.requires_grad = False
        
        # VGG'nin genellikle kullanılan katmanları
        self.feature_layers = {'3': 'relu_1_1', '8': 'relu_2_1', '17': 'relu_3_1', '26': 'relu_4_1'}
        self.vgg_layers = vgg[:27] # Sadece ihtiyacımız olan katmanları alalım

    def forward(self, pred, target):
        pred_features = self._get_features(pred)
        target_features = self._get_features(target)
        
        loss = 0.0
        for key in pred_features.keys():
            loss += F.mse_loss(pred_features[key], target_features[key])
            
        return loss

    def _get_features(self, x):
        features = {}
        for name, layer in self.vgg_layers._modules.items():
            x = layer(x)
            if name in self.feature_layers:
                features[self.feature_layers[name]] = x
        return features


class CombinedLoss(nn.Module):
    """
    GÜNCELLENDİ: Perceptual loss desteği eklendi.
    """
    def __init__(self, recon_weight=1.0, vq_weight=1.0, entropy_weight=0.01, 
                 perceptual_weight=0.0, loss_type='l1', device='cpu'):
        super().__init__()
        self.recon_weight = recon_weight
        self.vq_weight = vq_weight
        self.entropy_weight = entropy_weight
        self.perceptual_weight = perceptual_weight
        
        if loss_type.lower() not in ['l1', 'mse']:
            raise ValueError(f"Desteklenmeyen kayıp türü: {loss_type}. 'l1' veya 'mse' kullanın.")
        self.loss_type = loss_type

        # Perceptual loss'u sadece ağırlığı varsa başlat
        if self.perceptual_weight > 0:
            self.perceptual_loss = PerceptualLoss(device)

    def forward(self, pred, target, vq_loss, entropy_loss):
        # Yeniden yapılandırma kaybı
        if self.loss_type == 'l1':
            recon_loss = F.l1_loss(pred, target)
        else: # mse
            recon_loss = F.mse_loss(pred, target)

        # Perceptual loss
        perc_loss = torch.tensor(0.0, device=pred.device)
        if self.perceptual_weight > 0:
            perc_loss = self.perceptual_loss(pred, target)

        # Toplam kayıp
        total_loss = (self.recon_weight * recon_loss +
                      self.vq_weight * vq_loss +
                      self.entropy_weight * entropy_loss +
                      self.perceptual_weight * perc_loss)
        
        # Detaylı kayıpları bir sözlük olarak döndür
        detailed_losses = {
            'total': total_loss.item(),
            'reconstruction': recon_loss.item(),
            'perceptual': perc_loss.item(),
            'vq': vq_loss.item(),
            'entropy': entropy_loss.item()
        }
        
        return total_loss, detailed_losses

# PSNR metriği (eğitimde kullanmak için)
def psnr(img1, img2):
    mse = F.mse_loss(img1, img2)
    if mse == 0:
        return 100.0
    return 20 * torch.log10(1.0 / torch.sqrt(mse))

def calculate_entropy_loss(logits, indices):
    targets = indices.detach()
    logits = logits.contiguous().view(-1, logits.size(-1))
    targets = targets.reshape(-1)
    return F.cross_entropy(logits, targets)