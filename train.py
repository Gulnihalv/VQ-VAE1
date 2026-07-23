import os
import argparse
import torch
import torch.optim as optim
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
from utils.losses import CombinedLoss, psnr, calculate_entropy_loss
from models import VQCompressionModel
from models.encoder import Encoder
from models.decoder import Decoder
from models.vq import VectorQuantizerEMA
from models.entropy import EntropyModel
from utils.image_utils import create_dataloaders 
from config import MODEL_CONFIG, TRAIN_CONFIG, LOSS_CONFIG, MODEL_SAVE_DIR

# Komut satırı argümanlarını ayrıştırır
def parse_args():
    parser = argparse.ArgumentParser(description='Basit VQ-VAE Görüntü Sıkıştırma Eğitimi')
    parser.add_argument('--train_dir', type=str, default='data/DIV2K/DIV2K_train_HR', help='Eğitim veri seti dizini')
    parser.add_argument('--val_dir', type=str, default='data/DIV2K/DIV2K_valid_HR', help='Doğrulama veri seti dizini')
    parser.add_argument('--batch_size', type=int, default=TRAIN_CONFIG['batch_size'], help='Batch boyutu')
    parser.add_argument('--epochs', type=int, default=TRAIN_CONFIG['epochs'], help='Eğitim epoch sayısı')
    parser.add_argument('--lr', type=float, default=TRAIN_CONFIG['learning_rate'], help='Öğrenme oranı')
    parser.add_argument('--save_dir', type=str, default=MODEL_SAVE_DIR, help='Model kayıt dizini')
    parser.add_argument('--resume', type=str, default=None, help='Eğitime devam etmek için checkpoint dosyası')
    parser.add_argument('--no_cuda', action='store_true', help='CUDA kullanımını devre dışı bırak')
    return parser.parse_args()

# Modeli oluşturur
def create_model():
    encoder = Encoder(
        in_channels=MODEL_CONFIG['encoder']['in_channels'],
        latent_channels=MODEL_CONFIG['encoder']['latent_channels'],
        num_layers=MODEL_CONFIG['encoder']['num_layers'],
        downsampling_rate=MODEL_CONFIG['encoder']['downsampling_rate']
    )
    vq = VectorQuantizerEMA(
        num_embeddings=MODEL_CONFIG['vq']['num_embeddings'],
        embedding_dim=MODEL_CONFIG['vq']['embedding_dim'],
        commitment_coef=MODEL_CONFIG['vq']['commitment_coef']
    )
    decoder = Decoder(
        out_channels=MODEL_CONFIG['decoder']['out_channels'],
        latent_channels=MODEL_CONFIG['decoder']['latent_channels'],
        num_layers=MODEL_CONFIG['decoder']['num_layers'],
        downsampling_rate=MODEL_CONFIG['decoder']['downsampling_rate']
    )
    entropy_model = EntropyModel(
        num_embeddings=MODEL_CONFIG['entropy_model']['num_embeddings'],
        num_layers=MODEL_CONFIG['entropy_model']['num_layers'],
        hidden_dim=MODEL_CONFIG['entropy_model']['hidden_dim'],
        num_heads=MODEL_CONFIG['entropy_model']['num_heads']
    )
    model = VQCompressionModel(encoder, vq, decoder, entropy_model)
    return model

# Bir epoch boyunca eğitim yapar
def train_epoch(model, train_loader, optimizer, criterion, epoch, device):
    model.train()
    total_loss = 0
    pbar = tqdm(train_loader, desc=f'Epoch {epoch+1} [Train]')
    
    for images in pbar:
        images = images.to(device)
        optimizer.zero_grad()
        
        recon, indices, logits, vq_loss = model(images)
        entropy_loss = calculate_entropy_loss(logits, indices)
        
        loss, detailed_losses = criterion(recon, images, vq_loss, entropy_loss)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'recon': f"{detailed_losses['reconstruction']:.4f}",
            'perc': f"{detailed_losses['perceptual']:.4f}",
            'vq': f"{detailed_losses['vq']:.4f}"
        })
    return total_loss / len(train_loader)

# Bir epoch boyunca doğrulama yapar
def validate_epoch(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0
    total_psnr = 0
    with torch.no_grad():
        pbar = tqdm(val_loader, desc='Validation')
        for images in pbar:
            images = images.to(device)
            recon, indices, logits, vq_loss = model(images)
            entropy_loss = calculate_entropy_loss(logits, indices)
            
            loss, _ = criterion(recon, images, vq_loss, entropy_loss)
            batch_psnr = psnr(images, recon)
            
            total_loss += loss.item()
            total_psnr += batch_psnr.item()
            
            pbar.set_postfix({'val_loss': f"{loss.item():.4f}", 'val_psnr': f"{batch_psnr:.2f} dB"})
            
    avg_loss = total_loss / len(val_loader)
    avg_psnr = total_psnr / len(val_loader)
    return avg_loss, avg_psnr

# Modelin ve optimizer'ın checkpoint'ini kaydeder
def save_checkpoint(model, optimizer, epoch, loss, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }, save_path)
    print(f"Model kaydedildi: {save_path}")

# Örnek giriş ve çıkış görüntülerini kaydeder
def save_sample_images(images, reconstructions, epoch, save_dir):
    """Örnek görüntüleri kaydet"""
    # Görüntüleri CPU'ya taşı ve formatını düzenle (B, H, W, C)
    images = images.cpu().permute(0, 2, 3, 1).numpy()
    reconstructions = reconstructions.cpu().permute(0, 2, 3, 1).numpy()
    
    # En fazla 4 görüntü göster
    num_images = min(4, images.shape[0])
    
    plt.figure(figsize=(12, 6))
    for i in range(num_images):
        # Orijinal Görüntü
        plt.subplot(2, num_images, i + 1)
        plt.imshow(np.clip(images[i], 0, 1))
        plt.title(f"Orijinal {i+1}")
        plt.axis('off')
        
        # Yeniden Oluşturulan Görüntü
        plt.subplot(2, num_images, i + num_images + 1)
        plt.imshow(np.clip(reconstructions[i], 0, 1))
        plt.title(f"Recons {i+1}")
        plt.axis('off')
    
    # Kaydetme dizinini oluştur ve dosyayı kaydet
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f'recon_epoch_{epoch+1}.png')
    plt.savefig(save_path)
    plt.close()
    print(f"Örnek görüntüler şuraya kaydedildi: {save_path}")

# Ana eğitim döngüsünü başlatır
def main():
    args = parse_args()
    device = torch.device("cpu") # malesef train sürecini sadece cpu ile yapılabilecek şekilde ayarladım
    print(f"Cihaz: {device}")

    # Veri yükleyicileri oluştur
    train_loader, val_loader, train_dataset = create_dataloaders(
        args.train_dir,
        args.val_dir,
        batch_size=args.batch_size
    )

    # Modeli oluştur ve cihaza ata
    model = create_model().to(device)
    print(f"Model parametreleri: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")

    # Optimizasyon ve scheduler ayarları
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=TRAIN_CONFIG['weight_decay'])

    scheduler_config = TRAIN_CONFIG['scheduler'].copy()
    if 'type' in scheduler_config:
        del scheduler_config['type']
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, **scheduler_config)

    # Kayıp fonksiyonunu oluştur
    criterion = CombinedLoss(
        recon_weight=LOSS_CONFIG['weights']['reconstruction_weight'],
        perceptual_weight=LOSS_CONFIG['weights']['perceptual_weight'],
        vq_weight=LOSS_CONFIG['weights']['vq_weight'],
        entropy_weight=LOSS_CONFIG['weights']['entropy_weight'],
        loss_type=LOSS_CONFIG['loss_type'],
        device=device 
    ).to(device)

    start_epoch = 0
    best_val_loss = float('inf')

    # Checkpoint'ten devam etme işlemi
    if args.resume:
        if os.path.isfile(args.resume):
            print(f"=> Checkpoint yükleniyor '{args.resume}'")
            checkpoint = torch.load(args.resume, map_location=device)
            start_epoch = checkpoint['epoch'] + 1
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            best_val_loss = checkpoint.get('loss', float('inf'))
            print(f"=> Checkpoint yüklendi, epoch {checkpoint['epoch']} tamamlandı.")
        else:
            print(f"=> Checkpoint dosyası bulunamadı: '{args.resume}'")

    # Eğitim döngüsü
    for epoch in range(start_epoch, args.epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, epoch, device)
        val_loss, val_psnr = validate_epoch(model, val_loader, criterion, device)
        scheduler.step()

        print(f"\nEpoch {epoch+1}/{args.epochs} -> "
              f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val PSNR: {val_psnr:.2f} dB\n")

        # Her 5 epoch'ta bir örnek görüntü kaydet
        if (epoch + 1) % 5 == 0 or (epoch + 1) == args.epochs:
            model.eval()
            with torch.no_grad():
                val_images = next(iter(val_loader)).to(device)
                val_recons, _, _, _ = model(val_images)
                save_sample_images(val_images, val_recons, epoch,
                                 os.path.join(args.save_dir, 'images'))

        # En iyi modeli kaydet
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(model, optimizer, epoch, val_loss, os.path.join(args.save_dir, 'best_model.pth'))

        # Belirli aralıklarla modeli kaydet
        if (epoch + 1) % TRAIN_CONFIG['save_every'] == 0:
            save_checkpoint(model, optimizer, epoch, val_loss, os.path.join(args.save_dir, f'model_epoch_{epoch+1}.pth'))

        # Son modeli kaydet
        save_checkpoint(model, optimizer, epoch, val_loss, os.path.join(args.save_dir, 'last_model.pth'))

    print("Eğitim tamamlandı!")

if __name__ == "__main__":
    main()