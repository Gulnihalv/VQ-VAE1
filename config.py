import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TRAIN_DATA_DIR = "data/DIV2K/DIV2K_train_HR"
VAL_DATA_DIR = "data/DIV2K/DIV2K_valid_HR"
MODEL_SAVE_DIR = "checkpoints_simple"

MODEL_CONFIG = {
    # Encoder parametreleri
    "encoder": {
        "in_channels": 3,
        "latent_channels": 128,
        "num_layers": 4,
        "downsampling_rate": 8
    },
    
    # Vector Quantizer parametreleri
    "vq": {
        "num_embeddings": 1024,
        "embedding_dim": 128,    # encoder.latent_channels ile aynı olmalı
        "commitment_coef": 0.25
    },
    
    # Decoder parametreleri
    "decoder": {
        "out_channels": 3,
        "latent_channels": 128,  # encoder.latent_channels ile aynı olmalı
        "num_layers": 4,
        "downsampling_rate": 8
    },
    
    # Entropi modeli parametreleri
    "entropy_model": {
        "num_embeddings": 1024, # VQ.num_embeddings ile aynı olmalı
        "num_layers": 3,
        "hidden_dim": 256,
        "num_heads": 4
    }
}

LOSS_CONFIG = {
    "weights": {
        "reconstruction_weight": 1.2,  # L1 veya MSE kaybı için
        "perceptual_weight": 0.01, 
        "vq_weight": 1.0,
        "entropy_weight": 0.01
    },
    "loss_type": "mse"  # 'l1' veya 'mse' olabilir # ilk olarak 'l1' ile başladım, 80. epoch sonrası 'mse'ye geçtim
}

TRAIN_CONFIG = {
    "batch_size": 16,
    "learning_rate": 1e-4,
    "weight_decay": 1e-5,
    "epochs": 100,
    "save_every": 10,
    "early_stopping_patience": 20,
    "max_train_samples": None,
    "max_val_samples": None,
    
    "scheduler": {
        "type": "step",
        "step_size": 30,
        "gamma": 0.5
    }
}

AUGMENTATION_CONFIG = {
    "enabled": True,
    "rotation": 10,
    "brightness": 0.2, # ilk olarak 0.1 ile başladım 40.epoch sonrası 0.2'ye çıkardım
    "contrast": 0.3, # ilk olarak 0.1 ile başladım 40.epoch sonrası 0.1'e çıkardım. 90.epoch sonrası 0.3'e çıkardım
    "saturation": 0.3, # ilk olarak 0.1 ile başladım 40.epoch sonrası 0.1'e çıkardım. 90.epoch sonrası 0.3'e çıkardım
    "hue": 0.1, # ilk olarak 0.05 ile başladım 40.epoch sonrası 0.1'e çıkardım.
    "gaussian_blur": 0.1
}

# Veri ön işleme yapılandırması
DATA_CONFIG = {
    "image_size": 256,
    "crop_size": 256,
    "horizontal_flip": True
}