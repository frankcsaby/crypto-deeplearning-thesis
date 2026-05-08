import torch
import torch.nn as nn
import math

class TemporalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        self.pe = nn.Embedding(max_len, d_model)
        
    def forward(self, x):
        seq_len = x.size(1)
        positions = torch.arange(0, seq_len, device=x.device).unsqueeze(0)
        return x + self.pe(positions)

class TimeSeriesDecoder(nn.Module):
    def __init__(self, input_dim=7, d_model=128, num_heads=8, num_layers=6, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.input_projection = nn.Linear(input_dim, d_model)
        self.temporal_encoder = TemporalEmbedding(d_model)
        
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dropout=dropout, 
            batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(decoder_layer, num_layers=num_layers)
        self.output_layer = nn.Linear(d_model, 1)

    def generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        return mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))

    def forward(self, src):
        x = self.input_projection(src) * math.sqrt(self.d_model)
        x = self.temporal_encoder(x)
        mask = self.generate_square_subsequent_mask(src.size(1)).to(src.device)
        out = self.transformer(x, mask=mask, is_causal=True)
        return self.output_layer(out[:, -1, :])