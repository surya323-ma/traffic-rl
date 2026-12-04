"""Step 1: train the LSTM demand forecaster."""
import argparse
from src.forecaster import train

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--epochs", type=int, default=30)
    a = p.parse_args()
    train(a.episodes, a.epochs)
