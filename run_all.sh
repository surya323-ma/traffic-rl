#!/usr/bin/env bash
set -e
python train_forecaster.py
python train_agent.py --algo ppo
python train_agent.py --algo ppo --forecast
python evaluate.py --episodes 5
streamlit run app.py
