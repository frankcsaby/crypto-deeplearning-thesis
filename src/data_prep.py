import yfinance as yf
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch

def fetch_and_prepare_data(ticker="BTC-USD", seq_length=30):
    print(f"[{ticker}] Adatbázis letöltése és stacionárius transzformációja...")
    
    df = yf.download(ticker, start="2014-01-01", progress=False)
    if df.empty: return None, None, None, None

    # 1. Logaritmikus hozam (Stacionáris célváltozó és bemenet)
    df['Log_Ret'] = np.log(df['Close'] / df['Close'].shift(1))
    
    # 2. RSI (Momentum indikátor - 0 és 100 között, stacionáris)
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    df['RSI'] = 100 - (100 / (1 + (gain / loss)))
    
    # 3. Garman-Klass Volatilitás (Időfüggetlen szórásbecslés)
    log_hl = np.log(df['High'] / df['Low'])**2
    log_co = np.log(df['Close'] / df['Open'])**2
    df['Volat'] = np.sqrt(0.5 * log_hl - (2 * np.log(2) - 1) * log_co)
    
    # 4. Forgalom változása (Volume pct_change - stacionáris)
    df['Vol_Change'] = df['Volume'].pct_change()

    # 5. MACD Normalizálva (A nyers MACD helyett az árhoz viszonyítjuk)
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD_Norm'] = (ema12 - ema26) / df['Close']

    # 6. Távolság az 50 napos mozgóátlagtól (Záróár helyett!)
    ema50 = df['Close'].ewm(span=50, adjust=False).mean()
    df['EMA_50_Dist'] = (df['Close'] - ema50) / ema50

    # 7. Bollinger Szalag Szélesség (Piaci rezsim / szűkülés mérése)
    rolling_std = df['Close'].rolling(window=20).std()
    rolling_mean = df['Close'].rolling(window=20).mean()
    df['BB_Width'] = (rolling_std * 4) / rolling_mean

    df.dropna(inplace=True)
    last_close_price = df['Close'].iloc[-1].item()

    # 🚨 FONTOS: A Log_Ret most a legelső helyen (index 0) van a listában!
    features = ['Log_Ret', 'RSI', 'Volat', 'Vol_Change', 'MACD_Norm', 'EMA_50_Dist', 'BB_Width']
    data_vals = df[features].values
    
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data_vals)

    X = np.array([scaled_data[i:(i + seq_length)] for i in range(len(scaled_data) - seq_length)])
    
    # Mivel a 'Log_Ret' az index 0, a célváltozó az y-nál is a 0. oszlop!
    y = np.array([scaled_data[i + seq_length, 0] for i in range(len(scaled_data) - seq_length)]).reshape(-1, 1)
        
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32), scaler, last_close_price