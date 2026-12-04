import numpy as np
from src.demand import profile, sample_arrivals
from src.config import SCENARIOS, SIM_SECONDS


def test_profiles_and_arrivals():
    for s in SCENARIOS:
        p = profile(s)
        assert p.shape == (12, 4) and (p >= 0).all()
        a = sample_arrivals(p, np.random.default_rng(0))
        assert a.shape == (SIM_SECONDS, 4) and set(np.unique(a)) <= {0, 1}


def test_rush_flips_direction():
    p = profile("rush")
    assert p[0, 0] > p[0, 2] and p[-1, 2] > p[-1, 0]
