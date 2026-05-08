import yfinance as yf
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch

def fetch_and_prepare_data(ticker="BTC-USD", seq_length=30):
    print(f"[{ticker}] Adatbázis letöltése és kvantitatív transzformációja...")
    
    df = yf.download(ticker, start="2014-01-01", progress=False)
    if df.empty: return None, None, None, None

    # RSI
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    df['RSI'] = 100 - (100 / (1 + (gain / loss)))
    
    # Garman-Klass Volatility
    log_hl = np.log(df['High'] / df['Low'])**2
    log_co = np.log(df['Close'] / df['Open'])**2
    df['Volat'] = np.sqrt(0.5 * log_hl - (2 * np.log(2) - 1) * log_co)
    
    df['Log_Ret'] = np.log(df['Close'] / df['Close'].shift(1))
    
    df['Vol_Change'] = df['Volume'].pct_change()

    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = ema12 - ema26

    df['EMA_50'] = df['Close'].ewm(span=50, adjust=False).mean() / df['Close']

    df.dropna(inplace=True)
    last_close_price = df['Close'].iloc[-1].item()

    # StandardScaler
    features = ['Close', 'RSI', 'Volat', 'Log_Ret', 'Vol_Change', 'MACD', 'EMA_50']
    data_vals = df[features].values
    
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data_vals)

    X = np.array([scaled_data[i:(i + seq_length)] for i in range(len(scaled_data) - seq_length)])
    y = np.array([scaled_data[i + seq_length, 3] for i in range(len(scaled_data) - seq_length)]).reshape(-1, 1)
        
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32), scaler, last_close_price