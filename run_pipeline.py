import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from train import train_pipeline
from predict import predict_and_explain
from trade import autonomous_trading_decision

if __name__ == "__main__":
    print(" - Quantitative Crypto AI Pipeline Initialization -")
    
    # retrain the model
    # train_pipeline()
    
    predict_and_explain()
    autonomous_trading_decision()