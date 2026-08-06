import torch
import os
import numpy as np
import config
from model import GPTStyleTimeSeriesDecoder
from data_prep import fetch_and_prepare_data
from statsmodels.tsa.arima.model import ARIMA
import warnings
warnings.filterwarnings("ignore")

def autonomous_trading_decision():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda")

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    _, y_train, X_test, _, _, last_close, _ = fetch_and_prepare_data(
        config.TICKER, csv_path=config.BTC_CSV, seq_len=config.SEQ_LEN, test_split=config.TEST_SPLIT
    )
    
    latest_window = X_test[-1].unsqueeze(0).to(device)

    all_preds = []
    for seed in config.SEEDS:
        model = GPTStyleTimeSeriesDecoder(input_dim=config.INPUT_DIM).to(device)
        model_path = os.path.join(base_dir, config.MODELS_DIR, f"transformer_BTC_seed_{seed}.pth")
        
        if not os.path.exists(model_path):
            print(f"Error: {model_path} not found. Run training first.")
            return
            
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        model.eval()
        
        with torch.no_grad():
            pred = model(latest_window, return_full_sequence=False).item()
            all_preds.append(pred)
            
    ai_log_ret = np.mean(all_preds)
    ai_price = last_close * np.exp(ai_log_ret)
    
    print("Fitting ARIMA model to current trends for comparison...")
    hist_returns = y_train[-500:].numpy().flatten()
    
    try:
        arima_model = ARIMA(hist_returns, order=config.ARIMA_ORDER).fit()
        arima_log_ret = arima_model.forecast(steps=1)[0]
    except Exception as e:
        print(f"ARIMA convergence error: {e}")
        arima_log_ret = 0.0
        
    arima_price = last_close * np.exp(arima_log_ret)
    
    def get_signal(log_ret):
        if log_ret > config.SIGNAL_THRESHOLD: return "BUY"
        elif log_ret < -config.SIGNAL_THRESHOLD: return "SELL"
        else: return "HOLD"

    ai_signal = get_signal(ai_log_ret)
    arima_signal = get_signal(arima_log_ret)
    
    if ai_signal == arima_signal:
        consensus = f"STRONG CONSENSUS: Both models agree on {ai_signal}. Higher execution confidence."
    else:
        consensus = "DIVERGENCE: Statistical and AI models disagree. AI prediction is dominant."

    decision = {
        "last_close": last_close,
        "ai_log_ret": ai_log_ret,
        "ai_price": ai_price,
        "ai_signal": ai_signal,
        "arima_log_ret": arima_log_ret,
        "arima_price": arima_price,
        "arima_signal": arima_signal,
        "consensus": consensus,
    }

    print("\n" + "="*75)
    print("AI TRADER VS. CLASSICAL STATISTICS (ARIMA) - DAILY DECISION")
    print("="*75)
    print(f"Current (Last Close) BTC Price:   ${last_close:,.2f}\n")
    
    print("1. Deep Learning (GPT-Transformer Ensemble):")
    print(f"   Expected Log Return:   {ai_log_ret*100:+.3f}%")
    print(f"   Target Price (T+1):    ${ai_price:,.2f}")
    print(f"   Recommendation:        {ai_signal}\n")
    
    print("2. Classical Statistics (ARIMA 2,0,2):")
    print(f"   Expected Log Return:   {arima_log_ret*100:+.3f}%")
    print(f"   Target Price (T+1):    ${arima_price:,.2f}")
    print(f"   Recommendation:        {arima_signal}\n")
    
    print("-" * 75)
    print(consensus)
    print("="*75 + "\n")

    return decision

if __name__ == "__main__":
    autonomous_trading_decision()
