import torch
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from scipy import stats
import shap 
import config
from model import GPTStyleTimeSeriesDecoder
from data_prep import fetch_and_prepare_data
import warnings
warnings.filterwarnings("ignore")

def diebold_mariano_test(real, pred_1, pred_2):
    """Diebold-Mariano test for statistical significance."""
    e1 = (real - pred_1)**2
    e2 = (real - pred_2)**2
    d = e1 - e2
    stat = np.mean(d) / (np.sqrt(np.var(d, ddof=1) / len(d)) + 1e-9)
    p_val = 2 * (1 - stats.norm.cdf(abs(stat)))
    return stat, p_val

def calculate_drawdown(returns):
    """Calculates percentage drawdown from the running maximum based on cumulative returns."""
    cum_returns = np.exp(np.cumsum(returns))
    running_max = np.maximum.accumulate(cum_returns)
    drawdown = (cum_returns / running_max) - 1.0
    return drawdown * 100

def calculate_rolling_sharpe(returns, window=30):
    """Calculates the rolling Sharpe ratio (annualized using 365 days)."""
    rets_series = pd.Series(returns)
    rolling_mean = rets_series.rolling(window).mean()
    rolling_std = rets_series.rolling(window).std()
    rolling_sharpe = (rolling_mean) / (rolling_std + 1e-9) * np.sqrt(365)
    return rolling_sharpe

def signal_from_prediction(preds, threshold):
    """Converts predicted returns into trading signals (BUY/SELL/HOLD positions)."""
    return np.where(preds > threshold, 1.0, np.where(preds < -threshold, -1.0, 0.0))

def apply_strategy(signals, returns, fee):
    """Strategy returns: signal-scaled returns minus transaction costs on position changes."""
    position_changes = np.abs(np.diff(np.concatenate([[0.0], signals])))
    return signals * returns - fee * position_changes

def save_metrics(metrics, path):
    with open(path, "w") as f:
        for key, value in metrics.items():
            f.write(f"{key}: {value}\n")

def predict_and_explain():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda")
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(base_dir, config.RESULTS_DIR)
    os.makedirs(results_dir, exist_ok=True)
    
    X_train, y_train, X_test, y_test, _, _, feature_names = fetch_and_prepare_data(
        config.TICKER, csv_path=config.BTC_CSV, seq_len=config.SEQ_LEN, test_split=config.TEST_SPLIT
    )
    
    train_rets = y_train.numpy().flatten()
    test_rets = y_test.numpy().flatten()
    test_X = X_test.to(device)

    all_preds = []
    models = []
    for seed in config.SEEDS:
        model = GPTStyleTimeSeriesDecoder(input_dim=config.INPUT_DIM).to(device)
        model_path = os.path.join(base_dir, config.MODELS_DIR, f"transformer_BTC_seed_{seed}.pth")
        
        if not os.path.exists(model_path):
            print(f"Warning: {model_path} not found. Run training first.")
            return
            
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        model.eval()
        models.append(model)
        with torch.no_grad():
            all_preds.append(model(test_X, return_full_sequence=False).cpu().numpy().flatten())
            
    ensemble_preds = np.mean(all_preds, axis=0)

    print("ARIMA baseline")
    arima_preds = []
    hist = list(train_rets)
    for t in range(len(test_rets)):
        try:
            fit = ARIMA(hist, order=config.ARIMA_ORDER).fit()
            arima_preds.append(fit.forecast(steps=1)[0])
        except Exception:
            arima_preds.append(0.0)
        hist.append(test_rets[t])
    arima_preds = np.array(arima_preds)

    dm_stat, p_val = diebold_mariano_test(test_rets, arima_preds, ensemble_preds)
    print(f"\nDiebold-Mariano Test: Stat: {dm_stat:.3f}, p-value: {p_val:.4f}")
    
    ai_signals = signal_from_prediction(ensemble_preds, config.SIGNAL_THRESHOLD)
    arima_signals = signal_from_prediction(arima_preds, config.SIGNAL_THRESHOLD)
    
    ai_strategy_returns = apply_strategy(ai_signals, test_rets, config.TRANSACTION_FEE)
    arima_strategy_returns = apply_strategy(arima_signals, test_rets, config.TRANSACTION_FEE)

    actual_cumulative = np.exp(np.cumsum(test_rets))
    plt.figure(figsize=(12, 6))
    plt.plot(actual_cumulative, label='Actual Price', color='black', linewidth=2)
    plt.plot(np.exp(np.cumsum(ensemble_preds)), label='AI Prediction', color='blue', linestyle='--')
    plt.plot(np.exp(np.cumsum(arima_preds)), label='ARIMA Prediction', color='red', linestyle='-.')
    plt.title('Predicted vs Actual Price (Last 100 Days)')
    plt.xlabel('Days')
    plt.ylabel('Cumulative Return (Base = 1.0)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "prediction_vs_actual.png"))
    plt.close()

    plt.figure(figsize=(12, 6))
    plt.plot(actual_cumulative, label='Buy & Hold', color='black', linewidth=2)
    plt.plot(np.exp(np.cumsum(ai_strategy_returns)), label='AI Trading Strategy', color='green', linewidth=2)
    plt.plot(np.exp(np.cumsum(arima_strategy_returns)), label='ARIMA Trading Strategy', color='orange', linewidth=2)
    plt.title('Strategy Backtest Performance (100 Days)')
    plt.xlabel('Days')
    plt.ylabel('Portfolio Value (Base = 1.0)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "strategy_backtest.png"))
    plt.close()

    bh_drawdown = calculate_drawdown(test_rets)
    ai_drawdown = calculate_drawdown(ai_strategy_returns)
    arima_drawdown = calculate_drawdown(arima_strategy_returns)

    plt.figure(figsize=(12, 5))
    plt.fill_between(range(len(bh_drawdown)), bh_drawdown, 0, color='black', alpha=0.2, label='Buy & Hold')
    plt.plot(ai_drawdown, label='AI Strategy Drawdown', color='green', linewidth=1.5)
    plt.plot(arima_drawdown, label='ARIMA Strategy Drawdown', color='orange', linewidth=1.5)
    plt.title('Portfolio Drawdown')
    plt.xlabel('Days')
    plt.ylabel('Drawdown (%)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "drawdown_chart.png"))
    plt.close()

    bh_sharpe = calculate_rolling_sharpe(test_rets, window=20)
    ai_sharpe = calculate_rolling_sharpe(ai_strategy_returns, window=20)
    arima_sharpe = calculate_rolling_sharpe(arima_strategy_returns, window=20)

    plt.figure(figsize=(12, 5))
    plt.plot(bh_sharpe, label='Buy & Hold Sharpe', color='black', linestyle=':')
    plt.plot(ai_sharpe, label='AI Strategy Sharpe', color='green', linewidth=2)
    plt.plot(arima_sharpe, label='ARIMA Strategy Sharpe', color='orange', linewidth=2)
    plt.axhline(0, color='red', linestyle='--', alpha=0.5)
    plt.title('Risk-Adjusted Performance (20-Day Rolling Sharpe Ratio)')
    plt.xlabel('Days (Starts at day 20)')
    plt.ylabel('Sharpe Ratio')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "rolling_sharpe.png"))
    plt.close()

    background_data = X_train[-100:].to(device)
    explainer = shap.DeepExplainer(models[0], background_data)
    shap_values = explainer.shap_values(test_X, check_additivity=False)
    
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
        
    shap_vals_sq = np.squeeze(shap_values)
    axes_to_mean = tuple(range(shap_vals_sq.ndim - 1))
    avg_shap_values = np.abs(shap_vals_sq).mean(axis=axes_to_mean)
    
    plt.figure(figsize=(10, 6))
    plt.barh(feature_names, avg_shap_values, color='#3498db')
    plt.title("SHAP Feature Importance")
    plt.xlabel("Mean Absolute SHAP Value (Impact)")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "shap_importance.png"))
    plt.close()

    bh_total = actual_cumulative[-1] - 1
    ai_total = np.exp(np.cumsum(ai_strategy_returns))[-1] - 1
    arima_total = np.exp(np.cumsum(arima_strategy_returns))[-1] - 1

    def annualized_sharpe(rets):
        return float(np.mean(rets) / (np.std(rets) + 1e-9) * np.sqrt(365))

    def hit_rate(preds, actuals):
        return float(np.mean(np.sign(preds) == np.sign(actuals)))

    metrics = {
        "test_days": len(test_rets),
        "transaction_fee": config.TRANSACTION_FEE,
        "signal_threshold": config.SIGNAL_THRESHOLD,
        "dm_stat": round(float(dm_stat), 4),
        "dm_p_value": round(float(p_val), 4),
        "ai_total_return": round(float(ai_total), 4),
        "arima_total_return": round(float(arima_total), 4),
        "buy_and_hold_total_return": round(float(bh_total), 4),
        "ai_annualized_sharpe": round(annualized_sharpe(ai_strategy_returns), 4),
        "arima_annualized_sharpe": round(annualized_sharpe(arima_strategy_returns), 4),
        "buy_and_hold_annualized_sharpe": round(annualized_sharpe(test_rets), 4),
        "ai_hit_rate": round(hit_rate(ensemble_preds, test_rets), 4),
        "arima_hit_rate": round(hit_rate(arima_preds, test_rets), 4),
        "ai_max_drawdown_pct": round(float(np.min(ai_drawdown)), 4),
        "buy_and_hold_max_drawdown_pct": round(float(np.min(bh_drawdown)), 4),
    }
    save_metrics(metrics, os.path.join(results_dir, "metrics.txt"))
    print("Metrics saved to results/metrics.txt")
    print("Successfully saved the charts in the results folder.")

if __name__ == "__main__":
    predict_and_explain()
