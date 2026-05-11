import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    """
    Klasszikus 'Attention Is All You Need' Positional Encoding.
    Mivel a Transformer nem használ rekurziót (mint az RNN), 
    ez adja meg az adatpontok időbeli sorrendjének kontextusát.
    """
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        # Szinuszos és koszinuszos frekvenciák a pozíciók kódolásához
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # A pe tenzort pufferként regisztráljuk, hogy ne legyen tanítható paraméter (nem frissül a backprop alatt)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        # A bemeneti tenzorhoz (Batch, Seq_Len, Features) hozzáadjuk a pozíciós kódolást
        return x + self.pe[:, :x.size(1), :]

class TimeSeriesDecoder(nn.Module):
    """
    DECODER-ONLY ARCHITEKTÚRA (Hasonló a GPT modellhez).
    
    Megjegyzés az implementációhoz (Szakdolgozati védelemhez):
    Bár a PyTorch rendelkezik nn.TransformerDecoder osztállyal, az Encoder-Decoder 
    cross-attention mechanizmust is tartalmaz. Egy tiszta Decoder-Only (autoregresszív) 
    modell implementációja a PyTorch-ban az nn.TransformerEncoderLayer használatával 
    történik, egy Szigorú Ok-Okozati Maszk (Causal Mask) alkalmazása mellett.
    """
    def __init__(self, input_dim=7, d_model=128, num_heads=8, num_layers=6, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        
        # 1. Dimenzió kiterjesztése a Transformer számára
        self.input_projection = nn.Linear(input_dim, d_model)
        
        # 2. Időbeli kontextus betöltése
        self.pos_encoder = PositionalEncoding(d_model)
        
        # 3. GPT-stílusú Self-Attention rétegek
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=num_heads, 
            dropout=dropout, 
            batch_first=True, 
            norm_first=True # A modern Transformereknél (pl. GPT-3) a normalizáció a blokk elején van
        )
        self.transformer = nn.TransformerEncoder(decoder_layer, num_layers=num_layers)
        
        # 4. Kimeneti regressziós fej
        self.output_layer = nn.Linear(d_model, 1)

    def generate_causal_mask(self, sz):
        """
        Létrehozza az alsó háromszögmátrix maszkot (Causal Mask).
        Ez biztosítja, hogy a t időpontban lévő predikció csak az 1..t 
        időpontok adataira támaszkodhasson, a jövőbe (t+1) nem "lát" át.
        """
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        return mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))

    def forward(self, src):
        # Projekció és skálázás (az Attention is All You Need papír szerint)
        x = self.input_projection(src) * math.sqrt(self.d_model)
        
        # Pozíció hozzáadása
        x = self.pos_encoder(x)
        
        # Causal Mask generálása az aktuális szekvencia hosszára
        seq_len = src.size(1)
        causal_mask = self.generate_causal_mask(seq_len).to(src.device)
        
        # Forward pass a maszkkal
        out = self.transformer(x, mask=causal_mask, is_causal=True)
        
        # Csak a legutolsó időpillanat (a jövő) kimenetét vesszük figyelembe
        return self.output_layer(out[:, -1, :])