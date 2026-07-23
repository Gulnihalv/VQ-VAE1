import os
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision.transforms.functional as TF
import matplotlib.pyplot as plt
import random
import torch.nn.functional as F
from config import DATA_CONFIG, TRAIN_CONFIG, AUGMENTATION_CONFIG, DEVICE

def load_image(path):
    img = Image.open(path).convert('RGB')
    to_tensor = transforms.ToTensor()
    tensor = to_tensor(img).unsqueeze(0)
    return tensor.to(DEVICE)

def save_image(tensor, filename):
    """Tensor'ı görüntü olarak kaydet"""
    img = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    plt.imsave(filename, np.clip(img, 0, 1))

def preprocess_image_rectangular(image_path: str, downsampling_rate: int):
    """
    Dikdörtgen bir görüntüyü, en-boy oranını koruyarak ve padding ekleyerek ön işler.
    
    Args:
        image_path (str): İşlenecek görüntünün yolu.
        downsampling_rate (int): Modelin toplam aşağı örnekleme oranı.

    Returns:
        torch.Tensor: Doldurulmuş, modelin beklediği formatta tensör.
        tuple: Orijinal (yükseklik, genişlik) boyutları.
    """
    to_tensor = transforms.ToTensor()
    image = Image.open(image_path).convert('RGB')
    
    # Görüntüyü tensöre çevir ve orijinal boyutları al
    tensor = to_tensor(image)
    original_h, original_w = tensor.shape[1], tensor.shape[2]
    
    # Gerekli yeni yüksekliği ve genişliği hesapla (downsampling_rate'in katı olmalı)
    pad_h = (downsampling_rate - original_h % downsampling_rate) % downsampling_rate
    pad_w = (downsampling_rate - original_w % downsampling_rate) % downsampling_rate
    
    # Padding uygula: (sol, sağ, üst, alt)
    # Görüntünün sağına ve altına padding ekliyoruz
    padding = (0, pad_w, 0, pad_h)
    padded_tensor = F.pad(tensor, padding, mode='constant', value=0)
    
    # Model bir batch beklediği için fazladan bir boyut ekle ve cihaza gönder
    return padded_tensor.unsqueeze(0), (original_h, original_w)


class ImageDataset(Dataset):
    """
    Basit, config tabanlı augmentasyon destekli görüntü dataset'i.
    """
    def __init__(self, image_folder, max_size=None, augmentation_params=None):
        self.image_folder = image_folder
        self.augmentation_params = augmentation_params or {}
        
        valid_exts = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        self.image_paths = [os.path.join(root, f) for root, _, files in os.walk(image_folder) for f in files if os.path.splitext(f.lower())[1] in valid_exts]

        if max_size and max_size < len(self.image_paths):
            self.image_paths = random.sample(self.image_paths, max_size)
        
        self.transform = self._get_transform()
        
        print(f"Dataset initialized: {len(self.image_paths)} images found in {image_folder}.")
        if self.augmentation_params.get("enabled", False):
            print(f"Augmentation enabled with params: {self.augmentation_params}")

    def _get_transform(self):
        """Config'den gelen parametrelerle transform oluşturur."""
        params = self.augmentation_params
        
        # Augmentasyon kapalıysa veya parametre yoksa, temel transform'ları uygula
        if not params.get("enabled", False):
            return transforms.Compose([
                transforms.Resize(DATA_CONFIG['image_size']),
                transforms.RandomCrop(DATA_CONFIG['crop_size']),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor()
            ])

        # Augmentasyon açıksa, config'e göre transform listesi oluştur
        transform_list = [
            transforms.RandomResizedCrop(DATA_CONFIG['crop_size'], scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5)
        ]
        
        # Renk augmentasyonları
        transform_list.append(transforms.ColorJitter(
            brightness=params.get('brightness', 0),
            contrast=params.get('contrast', 0),
            saturation=params.get('saturation', 0),
            hue=params.get('hue', 0)
        ))

        # Rotasyon
        if params.get('rotation', 0) > 0:
            transform_list.append(transforms.RandomRotation(degrees=params['rotation']))
        
        # Tensor'a dönüştür
        transform_list.append(transforms.ToTensor())
        
        # Gaussian blur (tensor üzerinde)
        if params.get('gaussian_blur', 0) > 0:
            transform_list.append(transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)))
            
        return transforms.Compose(transform_list)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        try:
            img = Image.open(self.image_paths[idx]).convert('RGB')
            if self.transform:
                img = self.transform(img)
            return img
        except Exception as e:
            print(f"Hata: Görüntü yüklenemedi {self.image_paths[idx]}: {e}. Rastgele başka bir görüntü deneniyor.")
            return self.__getitem__(random.randint(0, len(self) - 1))

def create_dataloaders(train_dir, val_dir, batch_size=None, num_workers=4):
    """
    Basitleştirilmiş veri yükleyicileri oluşturur.
    Artık progressive augmentation yerine config'deki sabit augmentasyonu kullanır.
    """
    if batch_size is None:
        batch_size = TRAIN_CONFIG.get("batch_size", 16)
    
    # Eğitim veri seti (augmentasyon ile)
    train_dataset = ImageDataset(
        image_folder=train_dir,
        max_size=TRAIN_CONFIG.get("max_train_samples"),
        augmentation_params=AUGMENTATION_CONFIG  # config'den sabit parametreleri al
    )
    
    # Doğrulama veri seti (augmentasyon olmadan, sadece boyutlandırma ve tensöre çevirme)
    val_transform = transforms.Compose([
        transforms.Resize(DATA_CONFIG['image_size']),
        transforms.CenterCrop(DATA_CONFIG['crop_size']),
        transforms.ToTensor()
    ])
    val_dataset = ImageDataset(
        image_folder=val_dir,
        max_size=TRAIN_CONFIG.get("max_val_samples"),
        augmentation_params={'enabled': False} # Doğrulama setinde augmentasyon kapalı
    )
    
    # DataLoader'ları oluştur
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    print(f"Veri yükleyiciler oluşturuldu. Eğitim: {len(train_loader)} batch, Doğrulama: {len(val_loader)} batch")
    
    # Geriye uyumluluk için train_dataset'i de döndür
    return train_loader, val_loader, train_dataset