import torch
import torch.nn as nn
import torch.optim as optim
import os
import config
from model import GPTStyleTimeSeriesDecoder
from data_prep import fetch_and_prepare_data

def train_model(model, X_train, y_train, epochs=50, lr=0.001):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train, return_full_sequence=False)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()
        print(f"    Epoch {epoch:3d}/{epochs} - Loss: {loss.item():.6f}")

def train_pipeline():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda")

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base_dir, config.MODELS_DIR)
    os.makedirs(models_dir, exist_ok=True)

    print("Generative Pre-training on S&P 500 data...")
    X_pre, y_pre, _, _, _, _, _ = fetch_and_prepare_data(
        config.SP500_TICKER, csv_path=config.SP500_CSV, test_split=0
    )
    if X_pre is None:
        print("Error: Failed to load S&P 500 data.")
        return
    
    X_pre, y_pre = X_pre.to(device), y_pre.to(device)
    pretrained_model = GPTStyleTimeSeriesDecoder(input_dim=config.INPUT_DIM).to(device)
    train_model(pretrained_model, X_pre, y_pre, epochs=config.PRETRAIN_EPOCHS, lr=config.PRETRAIN_LR)
    print("Pre-training completed.")

    print("Fine-tuning on BTC data using Multi-Seed approach...")
    X_ft, y_ft, X_ft_test, y_ft_test, _, _, _ = fetch_and_prepare_data(
        config.TICKER, csv_path=config.BTC_CSV, test_split=config.TEST_SPLIT
    )
    if X_ft is None:
        print("Error: Failed to load BTC data.")
        return
    
    X_train_ft = X_ft.to(device)
    y_train_ft = y_ft.to(device)

    for seed in config.SEEDS:
        torch.manual_seed(seed)
        model = GPTStyleTimeSeriesDecoder(input_dim=config.INPUT_DIM).to(device)
        model.load_state_dict(pretrained_model.state_dict())
        print(f"Fine-tuning seed {seed}...")
        train_model(model, X_train_ft, y_train_ft, epochs=config.FINETUNE_EPOCHS, lr=config.FINETUNE_LR)
        
        model_path = os.path.join(models_dir, f"transformer_BTC_seed_{seed}.pth")
        torch.save(model.state_dict(), model_path)
        print(f"Seed {seed} fine-tuning completed.")

        if X_ft_test is not None:
            model.eval()
            with torch.no_grad():
                test_preds = model(X_ft_test.to(device), return_full_sequence=False)
                test_loss = nn.MSELoss()(test_preds, y_ft_test.to(device))
                print(f"    Seed {seed} test MSE: {test_loss.item():.6f}")

if __name__ == "__main__":
    train_pipeline()
