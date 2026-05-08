import torch
import os
import numpy as np
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
from model import TimeSeriesDecoder
from data_prep import fetch_and_prepare_data

def predict_future(ticker="BTC-USD"):
    SEQ_LENGTH = 30
    INPUT_DIM = 7
    MC_SAMPLES = 50 # Monte Carlo simulations
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, "saved_models", f"transformer_{ticker}.pth")
    
    X, y, scaler, last_close_price = fetch_and_prepare_data(ticker=ticker, seq_length=SEQ_LENGTH)
    if X is None or not os.path.exists(model_path): return

    model = TimeSeriesDecoder(input_dim=INPUT_DIM).to(device)
    model.load_state_dict(torch.load(model_path, weights_only=True))
    
    last_window = X[-1].unsqueeze(0).to(device)
    
    # Monte Carlo dropout
    model.train() 
    
    mc_predictions = []
    with torch.no_grad():
        with torch.cuda.amp.autocast():
            for _ in range(MC_SAMPLES):
                pred_sc = model(last_window).cpu().numpy()[0, 0]
                
                # Inverse transform with scaler
                dummy_t = np.zeros((1, 7))
                dummy_t[0, 3] = pred_sc
                tom_ret = scaler.inverse_transform(dummy_t)[0, 3]
                implied_price = last_close_price * np.exp(tom_ret)
                
                mc_predictions.append(implied_price)

    mc_predictions = np.array(mc_predictions)
    mean_pred = np.mean(mc_predictions)
    std_pred = np.std(mc_predictions)
    
    # 95% confidency interval calulate
    lower_bound = np.percentile(mc_predictions, 2.5)
    upper_bound = np.percentile(mc_predictions, 97.5)

    print(f"\n --- {ticker} QUANTITIVE PREDICTION (Tomorrow) ---")
    print(f" Current price (Closing): ${last_close_price:.2f}")
    print(f" Expected Value (Mean): ${mean_pred:.2f}")
    print(f" Uncertainty (Std): ±${std_pred:.2f}")
    print(f" 95% Confidence Interval: [${lower_bound:.2f} - ${upper_bound:.2f}]\n")

if __name__ == "__main__":
    predict_future()