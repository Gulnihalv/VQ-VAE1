import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

# ArithmeticCoder: Sembollerin dizilerini sıkıştırmak için tamsayı aritmetik kodlamasını uygular.
class ArithmeticCoder:
    def __init__(self, num_embeddings: int, precision_bits: int = 32):
        # Tamsayı aritmetik kodlama için kodlayıcı parametrelerini ve sabitlerini başlatır.
        if not (16 <= precision_bits <= 62):
            raise ValueError("Precision bits must be between 16 and 62.")
        self.precision_bits = precision_bits
        self.num_embeddings = num_embeddings
        self.max_value = (1 << self.precision_bits) - 1
        self.half = 1 << (self.precision_bits - 1)
        self.quarter = 1 << (self.precision_bits - 2)
        self.min_prob_float = 1e-9

    def _get_probs_and_cumulative(self, logits: torch.Tensor):
        # Logitleri olasılıklara dönüştürür, ardından tamsayı frekans ve kümülatif sayımlara çevirir.
        probs_tensor = F.softmax(logits, dim=-1)
        probs = probs_tensor.detach().cpu().numpy().astype(np.float64)
        probs = np.maximum(probs, self.min_prob_float)
        probs /= np.sum(probs)
        
        # Olasılıkları tamsayı frekanslara dönüştürerek kayan nokta hatalarını önler.
        counts = (probs * (self.quarter - self.num_embeddings)).astype(np.int64)
        counts = np.maximum(counts, 1)
        total_count = np.sum(counts)
        
        cumulative_counts = np.zeros(len(counts) + 1, dtype=np.int64)
        cumulative_counts[1:] = np.cumsum(counts)
        
        return total_count, cumulative_counts

    def encode(self, indices: torch.Tensor, entropy_model, device) -> bytes:
        # Sembol indekslerinden oluşan bir diziyi aritmetik kodlama ile sıkıştırılmış bit akışına kodlar.
        sample_indices = indices.flatten()
        num_symbols = len(sample_indices)
        
        low, high, pending_bits = 0, self.max_value, 0
        encoded_bits = []

        def output_bit(bit):
            # Bir bit çıktılar ve taşma durumları için bekleyen bitleri işler.
            nonlocal pending_bits
            encoded_bits.append(bit)
            for _ in range(pending_bits):
                encoded_bits.append(1 - bit)
            pending_bits = 0
            
        CONTEXT_WINDOW_SIZE = 512
        pbar = tqdm(range(num_symbols), desc="Encoding", leave=False)
        for pos in pbar:
            symbol = sample_indices[pos].item()
            with torch.no_grad():
                if pos == 0:
                    logits = torch.zeros(self.num_embeddings, device=device)
                else:
                    start_pos = max(0, pos - CONTEXT_WINDOW_SIZE)
                    context = sample_indices[start_pos:pos].unsqueeze(0).to(device)
                    logits = entropy_model(context)[0, -1]

            total_count, cumulative_counts = self._get_probs_and_cumulative(logits)
            range_size = high - low + 1
            
            # Kodlama aralığını tamsayı aritmetiği ile günceller.
            new_low = low + (range_size * cumulative_counts[symbol]) // total_count
            new_high = low + (range_size * cumulative_counts[symbol + 1]) // total_count - 1
            low, high = new_low, new_high

            while True:
                if high < self.half:
                    output_bit(0)
                elif low >= self.half:
                    output_bit(1)
                    low -= self.half; high -= self.half
                elif low >= self.quarter and high < 3 * self.quarter:
                    pending_bits += 1
                    low -= self.quarter; high -= self.quarter
                else:
                    break
                low <<= 1; high <<= 1; high |= 1

        pending_bits += 1
        output_bit(0 if low < self.quarter else 1)
        
        # Bitleri baytlara paketleyip çıktı olarak döndürür.
        num_bytes = (len(encoded_bits) + 7) // 8
        byte_array = bytearray(num_bytes)
        for i, bit in enumerate(encoded_bits):
            if bit: byte_array[i // 8] |= (1 << (7 - i % 8))
        return bytes(byte_array)

    def decode(self, data: bytes, num_symbols: int, entropy_model, device) -> torch.Tensor:
        # Sıkıştırılmış bit akışını tekrar sembol indeksleri dizisine çözer.
        bits = []
        for byte in data:
            for i in range(8): bits.append((byte >> (7 - i)) & 1)

        low, high = 0, self.max_value
        value = 0
        for i in range(self.precision_bits):
            if i < len(bits): value = (value << 1) | bits[i]
        
        decoded_indices = torch.zeros(num_symbols, dtype=torch.long, device=device)
        bit_pos = self.precision_bits
        
        CONTEXT_WINDOW_SIZE = 512
        pbar = tqdm(range(num_symbols), desc="Decoding", leave=False)
        for pos in pbar:
            with torch.no_grad():
                if pos == 0:
                    logits = torch.zeros(self.num_embeddings, device=device)
                else:
                    start_pos = max(0, pos - CONTEXT_WINDOW_SIZE)
                    context = decoded_indices[start_pos:pos].unsqueeze(0).to(device)
                    logits = entropy_model(context)[0, -1]

            total_count, cumulative_counts = self._get_probs_and_cumulative(logits)
            range_size = high - low + 1
            
            # Mevcut değere karşılık gelen sembolü tamsayı aritmetiği ile bulur.
            scaled_value = ((value - low + 1) * total_count - 1) // range_size
            symbol = np.searchsorted(cumulative_counts, scaled_value, side='right') - 1
            symbol = np.clip(symbol, 0, self.num_embeddings - 1)
            decoded_indices[pos] = symbol

            # Kodlama aralığını tamsayı aritmetiği ile günceller.
            new_low = low + (range_size * cumulative_counts[symbol]) // total_count
            new_high = low + (range_size * cumulative_counts[symbol + 1]) // total_count - 1
            low, high = new_low, new_high
            
            # Kodlama aralığını günceller ve yeni bitleri okur.
            while True:
                if high < self.half:  # Aralık alt yarıda ise, hiçbir şey yapma.
                    pass
                elif low >= self.half:  # Aralık üst yarıda ise, değer ve aralığı yarım aralığa kaydır.
                    value -= self.half; low -= self.half; high -= self.half
                elif low >= self.quarter and high < 3 * self.quarter:
                    # Aralık ortada ise, taşma durumunu yönet.
                    value -= self.quarter; low -= self.quarter; high -= self.quarter
                else:
                    break
                # Aralığı ve değeri bir bit sola kaydır, yeni biti oku.
                low <<= 1; high <<= 1; high |= 1
                value <<= 1
                if bit_pos < len(bits):
                    value |= bits[bit_pos]
                    bit_pos += 1
                    
        return decoded_indices.reshape(1, -1)