"""Baseline controllers and loader for trained agents. All have signature act(env, obs) -> 0/1."""
from .config import MODELS, MIN_GREEN


def fixed(period=30):
    return lambda env, obs: int(env.tin >= period)


def actuated(max_green=45):
    """Queue-actuated: keep green while cars are queued, switch when empty or at max green."""
    def act(env, obs):
        cur, oth = env.queues_by_phase()
        return int(env.tin >= MIN_GREEN and oth > 0 and (cur == 0 or env.tin >= max_green))
    return act


def max_pressure(margin=2):
    """Give green to the axis with the longer queue once it is clearly larger."""
    def act(env, obs):
        cur, oth = env.queues_by_phase()
        return int(env.tin >= MIN_GREEN and oth > cur + margin)
    return act


BASELINES = {"fixed": fixed, "actuated": actuated, "max_pressure": max_pressure}
LABELS = {"fixed": "Fixed-time (30 s)", "actuated": "Queue-actuated", "max_pressure": "Max-pressure rule",
          "ppo_base": "PPO (no forecast)", "ppo_forecast": "PPO + LSTM forecast",
          "dqn_base": "DQN (no forecast)", "dqn_forecast": "DQN + LSTM forecast"}


def label(name):
    return LABELS.get(name, name)


def _can_load_models():
    from importlib.util import find_spec
    return find_spec("stable_baselines3") is not None and find_spec("torch") is not None


def available():
    """Baselines always; trained agents only when torch + stable-baselines3 are installed."""
    names = list(BASELINES)
    if _can_load_models():
        names += sorted(p.stem for p in MODELS.glob("*.zip"))
    return names


def build(name):
    """Return (act_fn, uses_forecast)."""
    if name in BASELINES:
        return BASELINES[name](), False
    from stable_baselines3 import DQN, PPO
    model = (DQN if name.startswith("dqn") else PPO).load(MODELS / f"{name}.zip", device="cpu")
    return (lambda env, obs: int(model.predict(obs, deterministic=True)[0])), name.endswith("forecast")
