import sys
import os
import argparse

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from train import train_pipeline
from predict import predict_and_explain
from trade import autonomous_trading_decision
from report import generate_report

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quantitative Crypto AI Pipeline")
    parser.add_argument("--train", action="store_true", help="Retrain the models before predicting.")
    parser.add_argument("--no-predict", action="store_true", help="Skip the prediction/backtest step.")
    parser.add_argument("--no-trade", action="store_true", help="Skip the trading decision step.")
    parser.add_argument("--no-report", action="store_true", help="Skip the PDF report generation.")
    args = parser.parse_args()

    print(" - Quantitative Crypto AI Pipeline Initialization -")
    
    if args.train:
        train_pipeline()
    
    if not args.no_predict:
        predict_and_explain()
    
    decision = None
    if not args.no_trade:
        decision = autonomous_trading_decision()
    
    if not args.no_report:
        generate_report(decision)
