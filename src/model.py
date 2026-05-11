import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class TimeSeriesDecoder(nn.Module):
    def __init__(self, input_dim=7, d_model=128, num_heads=8, num_layers=6, dropout=0.1):
        super().__init__()
        self.d_model = d_model
    
        self.input_projection = nn.Linear(input_dim, d_model)
        
        # time context loading
        self.pos_encoder = PositionalEncoding(d_model)
        
        # GPT-style Self-Attention layer
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=num_heads, 
            dropout=dropout, 
            batch_first=True, 
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(decoder_layer, num_layers=num_layers)
        
        # output regression head
        self.output_layer = nn.Linear(d_model, 1)

    def generate_causal_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        return mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))

    def forward(self, src):
        # Projection and scaling
        x = self.input_projection(src) * math.sqrt(self.d_model)
        
        # Position adding
        x = self.pos_encoder(x)
        
        # Causal Mask generation to the actual seq length
        seq_len = src.size(1)
        causal_mask = self.generate_causal_mask(seq_len).to(src.device)
        
        # Forward pass with the mask
        out = self.transformer(x, mask=causal_mask, is_causal=True)
        
        return self.output_layer(out[:, -1, :])