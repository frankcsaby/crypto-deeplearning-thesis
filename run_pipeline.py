import sys
import os
import time

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from train import train_model
from predict import predict_future

TICKERS = ["BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD"]

def main():
    print("="*60)
    print("CRYPTO PIPELINE (YAHOO FINANCE, AMP ON, 7 INDICATOR)")
    print("="*60)
    
    total_start = time.time()

    for ticker in TICKERS:
        print(f"\n>>> Feldolgozás alatt: {ticker} <<<")
        
        train_model(ticker)
        predict_future(ticker)
            
    total_time = time.time() - total_start
    print("\n" + "="*60)
    print(f"SUCCESSFULLY DONE! Total runtime: {total_time:.1f} seconds.")
    print("="*60)

if __name__ == "__main__":
    main()