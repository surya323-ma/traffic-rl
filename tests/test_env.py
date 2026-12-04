from src.env import TrafficEnv
from src.controllers import fixed, actuated


def test_env_runs_and_reports_metrics():
    env = TrafficEnv(randomize=False)
    obs, info = env.reset(seed=1, options={"scenario": "rush"})
    assert obs.shape == env.observation_space.shape
    act = actuated()
    for _ in range(60):                       # 300 simulated seconds
        obs, r, term, trunc, info = env.step(act(env, obs))
        assert r <= 0 and env.observation_space.contains(obs)
    env.close()
    m = env.metrics()
    assert {"avg_queue", "avg_wait", "avg_travel", "throughput"} <= set(m)


def test_fixed_switches_after_period():
    env = TrafficEnv(randomize=False)
    obs, _ = env.reset(seed=2, options={"scenario": "balanced"})
    f, phases = fixed(30), set()
    for _ in range(20):
        obs, *_ , info = env.step(f(env, obs))
        phases.add(info["phase"])
    env.close()
    assert phases == {0, 1}
