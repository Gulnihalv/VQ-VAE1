import torch
import tarfile
import json
import argparse
import io
import os
from compression.arithmetic_coding import ArithmeticCoder
from train import create_model
from utils.image_utils import save_image, preprocess_image_rectangular
from utils.losses import psnr
import numpy as np
import cv2
from skimage.metrics import structural_similarity as ssim

def main():
    parser = argparse.ArgumentParser(description="Sıkıştırılmış dosyadan görüntüyü oluşturur.")
    parser.add_argument('--original_image_path', type=str, required=True, help='Karşılaştırma için orijinal görüntü.')
    parser.add_argument('--model_path', type=str, required=True, help='Eğitilmiş modelin yolu.')
    parser.add_argument('--input_path', type=str, required=True, help='Sıkıştırılmış dosyanın yolu.')
    parser.add_argument('--output_path', type=str, default='reconstructed_final.png', help='Çıktı dosya yolu.')
    args = parser.parse_args()

    device = torch.device("cpu")
    print(f"Kullanılan Cihaz: {device}") 
    model = create_model().to(device)
    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    with tarfile.open(args.input_path, "r:gz") as tar:
        metadata = json.loads(tar.extractfile("metadata.json").read().decode('utf-8'))
        indices_data = tar.extractfile("indices.bin").read()

    original_h, original_w = metadata['original_dims']
    
    coder = ArithmeticCoder(num_embeddings=model.vq.num_embeddings)
    downsampling_rate = model.encoder.downsampling_rate
    spatial_h = (original_h + downsampling_rate - 1) // downsampling_rate
    spatial_w = (original_w + downsampling_rate - 1) // downsampling_rate
    num_symbols = spatial_h * spatial_w

    indices = coder.decode(indices_data, num_symbols, model.entropy_model, device)
    
    with torch.no_grad():
        reconstructed_image = model.decode(indices, (spatial_h, spatial_w))
        reconstructed_image = reconstructed_image[:, :, :original_h, :original_w]

    save_image(reconstructed_image, args.output_path)
    print(f"Görüntü başarıyla yeniden oluşturuldu: {args.output_path}")

    # Performans Metrikleri
    original_tensor, _ = preprocess_image_rectangular(args.original_image_path, downsampling_rate)
    original_tensor = original_tensor.to(device)[:, :, :original_h, :original_w]

    psnr_value = psnr(original_tensor, reconstructed_image)
    bpp = (os.path.getsize(args.input_path) * 8) / (original_h * original_w)

    compressed_file_size_bytes = os.path.getsize(args.input_path)
    original_file_size_bytes = os.path.getsize(args.original_image_path)

    compression_ratio = 1.0
    savings_percentage = 0.0
    if compressed_file_size_bytes > 0:
        compression_ratio = original_file_size_bytes / compressed_file_size_bytes
        savings_percentage = (1 - (compressed_file_size_bytes / original_file_size_bytes)) * 100


    print("\n--- Performans Metrikleri ---")
    print(f"PSNR: {psnr_value:.2f} dB")
    print(f"BPP (Bits Per Pixel): {bpp:.4f}")

    # PyTorch tensor'lerini NumPy array'ine çeviriyoruz
    # squeeze(0) -> Batch boyutunu kaldırıyoruz (1, C, H, W) -> (C, H, W)
    # permute(1, 2, 0) -> Kanal sırasını değişiyor (C, H, W) -> (H, W, C)
    original_np = original_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    reconstructed_np = reconstructed_image.squeeze(0).permute(1, 2, 0).cpu().numpy()
    
    # Görüntüleri [0, 255] aralığına getirip 8-bit integer yapalım
    original_np = (original_np * 255).astype(np.uint8)
    reconstructed_np = (reconstructed_np * 255).astype(np.uint8)

    # NumPy array'lerini grayscale'e çevirelim
    original_gray = cv2.cvtColor(original_np, cv2.COLOR_RGB2GRAY)
    reconstructed_gray = cv2.cvtColor(reconstructed_np, cv2.COLOR_RGB2GRAY)

    # MS-SSIM hesaplayalım
    msssim_value = ssim(original_gray, reconstructed_gray)
    
    print(f"MS-SSIM: {msssim_value:.4f}")

    print(f"Sıkıştırma Oranı: {compression_ratio:.2f}x (Orijinal dosyadan {compression_ratio:.2f} kat daha küçük)")
    print(f"Boyut Tasarrufu: %{savings_percentage:.2f}")
    print("-----------------------------\n")

if __name__ == "__main__":
    main()