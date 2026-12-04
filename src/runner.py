"""Run one controller on one scenario/seed. Used by evaluate.py and the dashboard."""
from .controllers import build
from .env import TrafficEnv


def run_one(name, scenario, seed, record=False):
    act, use_fc = build(name)
    env = TrafficEnv(use_forecast=use_fc, randomize=False)
    obs, _ = env.reset(seed=seed, options={"scenario": scenario})
    rec, done = [], False
    while not done:
        obs, _, term, trunc, info = env.step(act(env, obs))
        done = term or trunc
        if record:
            rec.append(dict(t=info["t"], queue=info["queue"], phase=info["phase"]))
    env.close()
    return env.metrics(), rec
