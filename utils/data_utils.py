"""
Bu betik SADECE DIV2K veri setini indirmek için kullanılır:

    python utils/data_utils.py

Eğitim/doğrulama sırasında kullanılan asıl Dataset ve DataLoader'lar
utils/image_utils.py içindeki ImageDataset ve create_dataloaders
fonksiyonlarıdır.
"""

import os
import glob
from torch.utils.data import Dataset
from torchvision.datasets.utils import download_url, extract_archive


class DIV2KDataset(Dataset):
    """DIV2K veri setini indirmek ve dosya yollarını listelemek için yardımcı sınıf."""

    URLS = {
        'train_hr': 'http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip',
        'valid_hr': 'http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip',
    }

    def __init__(self, root_dir=None, split='train', download=False):
        """
        Args:
            root_dir (string): DIV2K görüntülerinin bulunduğu veya indirileceği ana klasör
            split (string): 'train' veya 'valid'
            download (bool): True ise, internet üzerinden indirilir
        """
        self.root_dir = root_dir or os.path.join(os.getcwd(), 'data', 'DIV2K')
        self.split = split

        if download:
            self._download_dataset()

        self._find_images()

        if len(self.image_paths) == 0:
            raise RuntimeError(
                f"Klasörde görüntü bulunamadı: {self._get_image_dir()}. "
                "download=True olarak ayarlayın veya klasörün doğru olduğundan emin olun."
            )

    def _get_image_dir(self):
        return os.path.join(self.root_dir, f"DIV2K_{self.split}_HR")

    def _download_dataset(self):
        """DIV2K yüksek çözünürlüklü (HR) görüntülerini indirir ve arşivi çıkartır."""
        os.makedirs(self.root_dir, exist_ok=True)

        url = self.URLS[f"{self.split}_hr"]
        filename = os.path.basename(url)
        download_path = os.path.join(self.root_dir, filename)
        extract_dir = self._get_image_dir()

        if os.path.exists(extract_dir):
            print(f"{filename} zaten çıkartılmış, indirme atlanıyor.")
            return

        print(f"{filename} indiriliyor...")
        download_url(url, self.root_dir, filename)

        print(f"{filename} çıkartılıyor...")
        extract_archive(download_path, self.root_dir)

    def _find_images(self):
        image_dir = self._get_image_dir()
        self.image_paths = sorted(glob.glob(os.path.join(image_dir, "*.png")))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        return self.image_paths[idx]


if __name__ == "__main__":
    DIV2KDataset(split='train', download=True)
    DIV2KDataset(split='valid', download=True)
    print("DIV2K veri seti hazır: data/DIV2K/")
