import torch
import tarfile
import io
import json
import argparse
import os
from compression.arithmetic_coding import ArithmeticCoder
from train import create_model 
from utils.image_utils import preprocess_image_rectangular

def main():
    parser = argparse.ArgumentParser(description="Görüntüyü VQ-VAE ile sıkıştırır.")
    parser.add_argument('--model_path', type=str, required=True, help='Eğitilmiş modelin yolu.')
    parser.add_argument('--image_path', type=str, required=True, help='Sıkıştırılacak görüntünün yolu.')
    parser.add_argument('--output_path', type=str, default='compressed.vqvae', help='Çıktı dosya yolu.')
    args = parser.parse_args()

    device = torch.device("cpu")
    print(f"Kullanılan Cihaz: {device}")
    model = create_model().to(device)
    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Görüntüyü ön işleme
    # Bu adım, görüntüyü modelin beklediği boyutlara ve formatlara dönüştürür.
    input_tensor, original_dims = preprocess_image_rectangular(
        args.image_path, model.encoder.downsampling_rate)
    input_tensor = input_tensor.to(device)

    with torch.no_grad():
        indices, _ = model.encode(input_tensor)

    coder = ArithmeticCoder(num_embeddings=model.vq.num_embeddings)
    indices_bitstream = coder.encode(indices, model.entropy_model, device)
    
    # Sıkıştırılmış veriyi tar dosyası olarak kaydet
    # Bu adım, sıkıştırılmış veriyi ve orijinal boyutları içeren bir metadata dosyasını içerir.
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    with tarfile.open(args.output_path, "w:gz") as tar:
        metadata = {'original_dims': original_dims}
        metadata_bytes = json.dumps(metadata).encode('utf-8')
        metadata_stream = io.BytesIO(metadata_bytes)
        tarinfo = tarfile.TarInfo(name="metadata.json")
        tarinfo.size = len(metadata_bytes)
        tar.addfile(tarinfo, metadata_stream)

        indices_stream = io.BytesIO(indices_bitstream)
        tarinfo = tarfile.TarInfo(name="indices.bin")
        tarinfo.size = len(indices_bitstream)
        tar.addfile(tarinfo, indices_stream)
        
    print(f"Görüntü başarıyla sıkıştırıldı: {args.output_path}")

if __name__ == "__main__":
    main()