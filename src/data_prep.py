import yfinance as yf
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch

def fetch_and_prepare_data(ticker="BTC-USD", seq_length=30):
    print(f"[{ticker}] Adatbázis letöltése és stacionárius transzformációja...")
    
    df = yf.download(ticker, start="2014-01-01", progress=False)
    if df.empty: return None, None, None, None

    # Logaritmic income
    df['Log_Ret'] = np.log(df['Close'] / df['Close'].shift(1))
    
    # RSI
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    df['RSI'] = 100 - (100 / (1 + (gain / loss)))
    
    # Garman-Klass volatility
    log_hl = np.log(df['High'] / df['Low'])**2
    log_co = np.log(df['Close'] / df['Open'])**2
    df['Volat'] = np.sqrt(0.5 * log_hl - (2 * np.log(2) - 1) * log_co)
    df['Vol_Change'] = df['Volume'].pct_change()

    # MACD normalization
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD_Norm'] = (ema12 - ema26) / df['Close']

    # distance to the 50 days moving price (instead of closing price !)
    ema50 = df['Close'].ewm(span=50, adjust=False).mean()
    df['EMA_50_Dist'] = (df['Close'] - ema50) / ema50

    # Bollinger Bands width
    rolling_std = df['Close'].rolling(window=20).std()
    rolling_mean = df['Close'].rolling(window=20).mean()
    df['BB_Width'] = (rolling_std * 4) / rolling_mean

    df.dropna(inplace=True)
    last_close_price = df['Close'].iloc[-1].item()

    features = ['Log_Ret', 'RSI', 'Volat', 'Vol_Change', 'MACD_Norm', 'EMA_50_Dist', 'BB_Width']
    data_vals = df[features].values
    
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data_vals)

    X = np.array([scaled_data[i:(i + seq_length)] for i in range(len(scaled_data) - seq_length)])
    y = np.array([scaled_data[i + seq_length, 0] for i in range(len(scaled_data) - seq_length)]).reshape(-1, 1)
        
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32), scaler, last_close_price