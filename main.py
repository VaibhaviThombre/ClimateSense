from __future__ import annotations

import argparse

from src.evaluate import create_prediction_report, generate_eda_outputs
from src.train_model import train_baselines, train_lstm


def main():
    parser = argparse.ArgumentParser(description="Rainfall Prediction using LSTM for Climate Data Analysis")
    parser.add_argument("--eda", action="store_true", help="Generate EDA plots and climate insights")
    parser.add_argument("--train", action="store_true", help="Train LSTM and baseline models")
    parser.add_argument("--epochs", type=int, default=35, help="LSTM training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size")
    args = parser.parse_args()

    if args.eda:
        _, insights = generate_eda_outputs()
        print(f"Generated EDA outputs for {insights['rows']:,} records.")

    if args.train:
        _, metrics, _ = train_lstm(epochs=args.epochs, batch_size=args.batch_size)
        leaderboard = train_baselines()
        report = create_prediction_report(metrics)
        print("LSTM metrics:", metrics)
        print("Baseline leaderboard:", leaderboard)
        print(f"Saved report: {report}")

    if not args.eda and not args.train:
        parser.print_help()


if __name__ == "__main__":
    main()

