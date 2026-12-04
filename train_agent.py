"""Step 2: train an RL agent. Saves models/<algo>_<base|forecast>.zip"""
import argparse
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.monitor import Monitor
from src.config import MODELS
from src.env import TrafficEnv

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["ppo", "dqn"], default="ppo")
    p.add_argument("--forecast", action="store_true", help="add the LSTM forecast to the state")
    p.add_argument("--timesteps", type=int, default=150_000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    env = Monitor(TrafficEnv(use_forecast=a.forecast, randomize=True))
    if a.algo == "ppo":
        model = PPO("MlpPolicy", env, n_steps=1440, batch_size=288, gamma=0.99, learning_rate=3e-4,
                    ent_coef=0.01, seed=a.seed, verbose=1, device="cpu")
    else:
        model = DQN("MlpPolicy", env, learning_rate=1e-3, buffer_size=50_000, learning_starts=1_000,
                    exploration_fraction=0.4, target_update_interval=500, seed=a.seed, verbose=1, device="cpu")
    model.learn(total_timesteps=a.timesteps)
    MODELS.mkdir(exist_ok=True)
    name = f"{a.algo}_{'forecast' if a.forecast else 'base'}"
    model.save(MODELS / name)
    print("saved", MODELS / f"{name}.zip")
