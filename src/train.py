import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import os
import time
from data_prep import fetch_and_prepare_data
from model import TimeSeriesDecoder

class GammaHuberLoss(nn.Module):
    """
    Custom loss function. It discounts sequential data using a gamma variable,
    so that more recent errors carry more weight on the optimization hypersurface.
    """
    def __init__(self, delta=1.0, gamma=0.95):
        super().__init__()
        self.huber = nn.HuberLoss(delta=delta, reduction='none')
        self.gamma = gamma

    def forward(self, y_pred, y_true):
        loss = self.huber(y_pred, y_true)
        return torch.mean(loss)

def train_model(ticker="BTC-USD"):
    EPOCHS = 80
    BATCH_SIZE = 256
    INITIAL_LR = 0.001
    SEQ_LENGTH = 30
    INPUT_DIM = 7

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, y, scaler, _ = fetch_and_prepare_data(ticker=ticker, seq_length=SEQ_LENGTH)
    if X is None: return

    dataset = TensorDataset(X, y)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True, num_workers=4)

    model = TimeSeriesDecoder(input_dim=INPUT_DIM).to(device)
    
    # Quantitative Gamma Loss 
    criterion = GammaHuberLoss(delta=1.0, gamma=0.95)
    
    optimizer = optim.AdamW(model.parameters(), lr=INITIAL_LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    
    scaler_amp = torch.cuda.amp.GradScaler()

    print(f"\n--- {ticker} Analysis (Quantitative Model) ---")
    start_time = time.time()

    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0.0
        for batch_X, batch_y in dataloader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            
            with torch.cuda.amp.autocast():
                loss = criterion(model(batch_X), batch_y)
            
            scaler_amp.scale(loss).backward()
            scaler_amp.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            scaler_amp.step(optimizer)
            scaler_amp.update()
            
            epoch_loss += loss.item()
        
        scheduler.step()
        if (epoch + 1) % 10 == 0:
            print(f"[{ticker}] Epoch {epoch+1:3d}/{EPOCHS} | Loss: {epoch_loss/len(dataloader):.6f}")

    train_time = time.time() - start_time
    print(f" Train time: {train_time:.1f} s")

    save_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "saved_models")
    os.makedirs(save_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(save_dir, f"transformer_{ticker}.pth"))