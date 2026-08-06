import yfinance as yf
import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
import os
import warnings
warnings.filterwarnings("ignore")

def fetch_and_prepare_data(ticker, csv_path="data.csv", seq_len=30, test_split=100):
    """
    Loads data from the local CSV cache (or Yahoo Finance if missing),
    computes technical indicators, and converts them into PyTorch tensors
    for the Transformer. Returns a train/test split; the scaler is fit on
    the training portion only to avoid data leakage.
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    full_csv_path = os.path.join(base_dir, csv_path)

    if os.path.exists(full_csv_path):
        df = pd.read_csv(full_csv_path, index_col=0, parse_dates=True)
    else:
        df = yf.download(ticker, start="2014-01-01", progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)
        df.to_csv(full_csv_path)

    df['Log_Ret'] = np.log(df['Close'] / df['Close'].shift(1))
    
    df['Volatility_14'] = df['Log_Ret'].rolling(window=14).std()
    df['SMA_14'] = df['Close'].rolling(window=14).mean() / df['Close'] - 1
    df['SMA_50'] = df['Close'].rolling(window=50).mean() / df['Close'] - 1
    
    df['High_Low'] = (df['High'] - df['Low']) / df['Close']
    df['Close_Open'] = (df['Close'] - df['Open']) / df['Close']
    
    df['Mom_3'] = df['Close'] / df['Close'].shift(3) - 1
    df['Mom_7'] = df['Close'] / df['Close'].shift(7) - 1
    
    df['Vol_Change'] = df['Volume'].pct_change()

    df['Target'] = df['Log_Ret'].shift(-1)

    feature_names = [
        'Log_Ret', 'Volatility_14', 'SMA_14', 'SMA_50', 
        'High_Low', 'Close_Open', 'Mom_3', 'Mom_7', 'Vol_Change'
    ]

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df = df.dropna(subset=feature_names)
    
    last_close = float(df['Close'].iloc[-1])

    features = df[feature_names].values
    targets = df['Target'].fillna(0.0).values

    scaler = StandardScaler()
    if test_split and test_split < len(features):
        scaler.fit(features[:-test_split])
        features_scaled = scaler.transform(features)
    else:
        features_scaled = scaler.fit_transform(features)

    X, y = [], []
    for i in range(len(features_scaled) - seq_len + 1):
        X.append(features_scaled[i : i + seq_len])
        y.append(targets[i + seq_len - 1])

    X = torch.tensor(np.array(X), dtype=torch.float32)
    y = torch.tensor(np.array(y), dtype=torch.float32).unsqueeze(1)

    if test_split and test_split < len(X):
        return (X[:-test_split], y[:-test_split],
                X[-test_split:], y[-test_split:],
                scaler, last_close, feature_names)
    return X, y, None, None, scaler, last_close, feature_names
