import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    """
    Positional encoding to provide temporal context to the Transformer.
    """
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return x

class GPTStyleTimeSeriesDecoder(nn.Module):
    """
    GPT-style (decoder-only, causal) Transformer network for time series
    prediction. Uses a causal mask to prevent peeking into the future.
    """
    def __init__(self, input_dim=9, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.1):
        super().__init__()
        self.input_linear = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=dim_feedforward, 
            dropout=dropout, 
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_linear = nn.Linear(d_model, 1)
        
    def forward(self, src, return_full_sequence=False):
        x = self.input_linear(src)
        x = self.pos_encoder(x)
        
        seq_len = src.size(1)
        mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=src.device)
        
        output = self.transformer(x, mask=mask, is_causal=True)
        
        if return_full_sequence:
            return self.output_linear(output)
        else:
            return self.output_linear(output[:, -1, :])