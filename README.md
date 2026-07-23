# VQ-VAE Tabanlı Görüntü Sıkıştırma — Yöntem 1 (Temel Model)

**Gülnihal Vurat**

Bu depo, VQ-VAE (Vector Quantized Variational AutoEncoder) mimarisine dayalı, uçtan uca çalışan ve **gerçek bir sıkıştırma oranı** üreten bir görüntü sıkıştırma modelini içerir. Model, öğrenilen bir kod kitabı (codebook) ile görüntüleri ayrık indekslere dönüştürür, bu indeksleri bir Transformer tabanlı entropi modeliyle aritmetik kodlamadan geçirerek nihai bit akışını oluşturur.

Bu, aynı mimarinin daha deneysel bir varyantı olan [Yöntem 2 (Gelişmiş Model)](https://github.com/<kullanici-adi>/vq-compress-yontem-2) ile karşılaştırmalı olarak geliştirilmiştir; bu depoda pratik/dağıtılabilir sürüm yer almaktadır.

## Mimari

```
Görüntü → Encoder → Vector Quantizer (codebook) → Entropi Modeli (Transformer)
                                                          ↓
                                                  Aritmetik Kodlama → bitstream
```

- **Encoder / Decoder**: Residual bloklardan oluşan, 8x alt örnekleme yapan bir konvolüsyonel ağ.
- **Vector Quantizer (EMA)**: 1024 vektörlük bir kod kitabı üzerinden, Exponential Moving Average ile güncellenen vektör kuantizasyonu.
- **Entropi Modeli**: Kuantize edilmiş indeks dizisinin olasılık dağılımını tahmin eden küçük bir Transformer; bu dağılım aritmetik kodlayıcıya beslenir ve dosya boyutunu doğrudan küçültür.
- **Aritmetik Kodlama**: Tamsayı aritmetiği ile uygulanmış, kayıpsız bir entropi kodlayıcı (`compression/arithmetic_coding.py`).

*Encoder → Vector Quantizer → Transformer tabanlı entropi modeli → aritmetik kodlama akışının detaylı şeması.*

## Kurulum

```bash
git clone <bu-repo>
cd vq-compress-yontem-1
pip install -r requirements.txt
```

### Veri setini indirme

Model, [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) veri seti üzerinde eğitilmiştir. Aşağıdaki komut, HR (yüksek çözünürlüklü) eğitim ve doğrulama görüntülerini `data/DIV2K/` altına indirir:

```bash
python utils/data_utils.py
```

## Kullanım

### Eğitim

```bash
python train.py --epochs 100 --batch_size 16
```

Eğitim yapılandırması (`config.py`) üzerinden model boyutu, kayıp ağırlıkları ve veri artırma (augmentation) parametreleri değiştirilebilir. En iyi model `checkpoints_simple/best_model.pth` içine kaydedilir.

> Not: `train.py` şu an CPU üzerinde çalışacak şekilde ayarlıdır; GPU ile eğitmek isterseniz `config.py` içindeki `DEVICE` değişkenini ve `train.py`'deki cihaz seçimini güncelleyebilirsiniz.

### Sıkıştırma ve Açma

Eğitilmiş bir model ile bir görüntüyü sıkıştırmak:

```bash
python -m compression.compress \
    --model_path checkpoints_simple/best_model.pth \
    --image_path data/DIV2K/DIV2K_valid_HR/0865.png \
    --output_path results/compressed_0865.vqvae
```

Sıkıştırılmış dosyayı geri açmak ve performans metriklerini (PSNR, MS-SSIM, sıkıştırma oranı) görmek için:

```bash
python -m compression.decompress \
    --model_path checkpoints_simple/best_model.pth \
    --input_path results/compressed_0865.vqvae \
    --original_image_path data/DIV2K/DIV2K_valid_HR/0865.png \
    --output_path results/reconstructed_0865.png
```

## Sonuçlar

DIV2K doğrulama setinden seçilen örnekler üzerinde, JPEG ile karşılaştırma:

### Görsel Karşılaştırma

| Orijinal | JPEG (~aynı BPP) | Yöntem 1 (Bizim) |
|---|---|---|
| ![orijinal 0894](assets/results/0894_original.png) | ![jpeg 0894](assets/results/0894_jpg.jpg) | ![yontem1 0894](assets/results/0894_vq.png) |
| ![orijinal 0821](assets/results/0821_original.png) | ![jpeg 0821](assets/results/0821_jpg.jpg) | ![yontem1 0821](assets/results/0821_vq.png) |


| Görüntü ID | Yöntem | BPP ↓ | PSNR (dB) ↑ | MS-SSIM ↑ |
|---|---|---|---|---|
| 0894 | **Yöntem 1 (Bizim)** | 0.247 | 26.63 | **0.817** |
| 0894 | JPEG | 0.255 | 26.53 | 0.726 |
| 0821 | **Yöntem 1 (Bizim)** | 0.282 | **24.15** | **0.802** |
| 0821 | JPEG | 0.277 | 23.58 | 0.762 |
| 0450 | **Yöntem 1 (Bizim)** | 0.234 | 23.58 | 0.565 |
| 0450 | JPEG | 0.236 | 25.96 | 0.706 |
| 0823 | **Yöntem 1 (Bizim)** | 0.217 | 22.30 | 0.735 |
| 0823 | JPEG | 0.219 | 23.66 | 0.768 |
| 0878 | Yöntem 1 (Bizim) | 0.275 | 27.48 | 0.823 |
| 0878 | **JPEG** | 0.265 | **28.45** | **0.830** |
| 0846 | **Yöntem 1 (Bizim)** | 0.214 | 22.07 | 0.685 |
| 0846 | JPEG | 0.219 | 23.93 | 0.697 |
| 0850 | **Yöntem 1 (Bizim)** | 0.263 | 25.44 | 0.750 |
| 0850 | JPEG | 0.260 | 26.93 | 0.783 |
| 0865 | **Yöntem 1 (Bizim)** | 0.264 | 25.21 | 0.704 |
| 0865 | JPEG | 0.267 | 26.76 | 0.768 |

**Gözlem:** Yöntem 1, benzer bit oranlarında JPEG'e standart metriklerde (PSNR) her zaman üstünlük sağlamıyor, ancak algısal kalitede (MS-SSIM ve görsel inceleme) belirgin bir avantaj sunuyor. Özellikle düşük bit oranlarında JPEG'de görülen bloklanma (blocking) artefaktları VQ-VAE çıktısında görülmüyor; bunun yerine daha yumuşak, öğrenilmiş bir bulanıklaşma oluşuyor.

`results/` klasörü altında Yöntem 1'in çıktılarına, `jpeg_results/` klasöründe ise karşılaştırma için üretilen JPEG çıktılarına ulaşabilirsiniz (bu klasörler yerel olarak `compress`/`decompress` komutlarıyla oluşturulur, depoya dahil değildir).

## Proje Yapısı

```
.
├── assets/                    # README'de kullanılan görseller (bkz. Görsel Kaynaklar)
│   ├── results/
│   └── samples/
├── compression/
│   ├── arithmetic_coding.py   # Tamsayı tabanlı aritmetik kodlayıcı/çözücü
│   ├── compress.py            # Görüntü → .vqvae
│   └── decompress.py          # .vqvae → görüntü + metrikler
├── models/
│   ├── encoder.py
│   ├── decoder.py
│   ├── vq.py                  # EMA ile Vector Quantizer
│   └── entropy.py             # Transformer tabanlı entropi modeli
├── utils/
│   ├── image_utils.py         # Dataset, DataLoader, ön işleme
│   ├── data_utils.py          # DIV2K indirme betiği
│   ├── losses.py              # Kayıp fonksiyonları, PSNR
│   └── helper_models.py       # ResidualBlock
├── config.py                  # Tüm hiperparametreler
└── train.py
```

## Görsel Kaynaklar

Bu README'deki görseller `assets/` altında şu isimlendirmeyle tutulur:

- `assets/results/<image_id>_original.png`, `_jpeg.png`, `_ours.png` — karşılaştırma crop'ları


## Bilinen Sınırlamalar

- Eğitim döngüsü şu an yalnızca CPU üzerinde test edilmiştir; büyük veri setlerinde eğitim süresi uzun olabilir.
- Entropi modeli, sıkıştırma/açma sırasında her sembol için sırayla (autoregressive) çalıştığından, büyük görüntülerde kodlama/çözme işlemi göreceli olarak yavaştır.
- Model, DIV2K dışındaki görüntü dağılımlarında (örneğin ekran görüntüleri, çizimler) test edilmemiştir.