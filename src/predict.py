import torch
import os
import numpy as np
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
from model import GPTStyleTimeSeriesDecoder # 🚨 GPT-stílusú modell hívása!
from data_prep import fetch_and_prepare_data

def calculate_max_drawdown(cumulative_returns):
    """Kiszámítja a maximális historikus visszaesést (Max Drawdown)."""
    running_max = np.maximum.accumulate(cumulative_returns)
    drawdowns = (cumulative_returns - running_max) / running_max
    return np.min(drawdowns) * 100 # Százalékos formátum

def predict_future(ticker="BTC-USD"):
    SEQ_LENGTH = 30
    INPUT_DIM = 7
    MC_SAMPLES = 50 
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, "saved_models", f"transformer_{ticker}.pth")
    
    X, y, scaler, last_close_price = fetch_and_prepare_data(ticker=ticker, seq_length=SEQ_LENGTH)
    if X is None or not os.path.exists(model_path): return

    model = GPTStyleTimeSeriesDecoder(input_dim=INPUT_DIM).to(device)
    model.load_state_dict(torch.load(model_path, weights_only=True))
    
    # --- I. AKADÉMIAI BACKTEST ÉS METRIKÁK ---
    model.eval()
    test_X = X[-100:].to(device)
    with torch.no_grad():
        with torch.cuda.amp.autocast():
            preds_scaled = model(test_X).cpu().numpy().flatten()
            
    # Visszaalakítás (Log_Ret most az index 0-nál van!)
    dummy_p, dummy_r = np.zeros((100, 7)), np.zeros((100, 7))
    dummy_p[:, 0] = preds_scaled
    dummy_r[:, 0] = y[-100:].numpy().flatten()
    
    pred_returns = scaler.inverse_transform(dummy_p)[:, 0]
    real_returns = scaler.inverse_transform(dummy_r)[:, 0]

    # Kereskedési logika és Metrikák
    signals = np.sign(pred_returns)
    strategy_returns = signals * real_returns
    
    # 1. Alapvető Regressziós Metrikák
    rmse = np.sqrt(mean_squared_error(real_returns, pred_returns))
    mae = mean_absolute_error(real_returns, pred_returns)
    
    # 2. Irány kitalálásának pontossága (Hit Rate)
    hit_rate = np.mean(signals == np.sign(real_returns)) * 100
    
    # 3. Pénzügyi Kockázati Metrikák
    # Sharpe Ratio (Évesített, kriptónál 365 napos naptárral számolva)
    sharpe_ratio = np.sqrt(365) * (np.mean(strategy_returns) / (np.std(strategy_returns) + 1e-9))
    
    cum_strategy = np.exp(np.cumsum(strategy_returns))
    cum_market = np.exp(np.cumsum(real_returns))
    
    max_dd_ai = calculate_max_drawdown(cum_strategy)
    max_dd_market = calculate_max_drawdown(cum_market)

    print(f"\n📊 --- {ticker} AKADÉMIAI MODELL KIÉRTÉKELÉS (Utolsó 100 nap) ---")
    print(f"Statisztikai Hibák:  RMSE: {rmse:.4f} | MAE: {mae:.4f}")
    print(f"Prediktív Pontosság: Hit Rate (Irány): {hit_rate:.2f}%")
    print(f"Kockázati Mutatók:   AI Sharpe Ratio: {sharpe_ratio:.2f}")
    print(f"Max Veszteség (DD):  AI: {max_dd_ai:.2f}% | Piac: {max_dd_market:.2f}%")
    print(f"Összesített Profit:  AI: {(cum_strategy[-1] - 1)*100:.2f}% | Piac: {(cum_market[-1] - 1)*100:.2f}%")

    # Tudományos ábrázolás mentése
    plt.figure(figsize=(10, 5))
    plt.plot(cum_market, label="Piac (Buy & Hold)", color="#7f8c8d", linestyle="--", alpha=0.8)
    plt.plot(cum_strategy, label=f"Transformer (Sharpe: {sharpe_ratio:.2f})", color="#27ae60", linewidth=2)
    plt.fill_between(range(100), cum_market, cum_strategy, where=(cum_strategy > cum_market), color='#2ecc71', alpha=0.2)
    plt.title(f"{ticker} Out-of-Sample Teljesítmény")
    plt.ylabel("Kumulatív Hozam Szorzó")
    plt.xlabel("Napok")
    plt.legend()
    plt.grid(True, alpha=0.3)
    res_dir = os.path.join(base_dir, "results")
    plt.savefig(os.path.join(res_dir, f"academic_backtest_{ticker}.png"))
    plt.close()

    # --- II. MONTE CARLO SZTOCHASZTIKUS INFERENCIA (HOLNAPRA) ---
    last_window = X[-1].unsqueeze(0).to(device)
    model.train() # Dropout bekapcsolva hagyása a bizonytalanságméréshez
    
    mc_predictions = []
    with torch.no_grad():
        with torch.cuda.amp.autocast():
            for _ in range(MC_SAMPLES):
                pred_sc = model(last_window).cpu().numpy()[0, 0]
                dummy_t = np.zeros((1, 7))
                dummy_t[0, 0] = pred_sc
                tom_ret = scaler.inverse_transform(dummy_t)[0, 0]
                implied_price = last_close_price * np.exp(tom_ret)
                mc_predictions.append(implied_price)

    mc_predictions = np.array(mc_predictions)
    mean_pred = np.mean(mc_predictions)
    lower_bound = np.percentile(mc_predictions, 2.5)
    upper_bound = np.percentile(mc_predictions, 97.5)

    print(f"\n🔮 --- {ticker} KVANTITATÍV PREDÍKCIÓ ---")
    print(f"Jelenlegi Záróár: ${last_close_price:.2f}")
    print(f"Várható Érték:    ${mean_pred:.2f} (95% CI: [${lower_bound:.2f} - ${upper_bound:.2f}])\n")

if __name__ == "__main__":
    predict_future()