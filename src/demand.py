"""Time-varying traffic demand (vehicles/hour per arm) for three scenarios."""
import numpy as np
from .config import SIM_SECONDS, SEG


def profile(scenario: str, scale: float = 1.0) -> np.ndarray:
    """Return array (segments, 4) of veh/h for arms [N, S, E, W]."""
    n = SIM_SECONDS // SEG
    p = np.zeros((n, 4))
    for s in range(n):
        t = s * SEG
        if scenario == "balanced":
            ns = ew = 500
        elif scenario == "rush":            # direction of the peak flips at 30 min
            ns, ew = (1000, 300) if t < 1800 else (300, 1000)
        elif scenario == "surge":           # sudden east-west burst from 20 to 30 min
            ns, ew = 350, (1100 if 1200 <= t < 1800 else 350)
        else:
            raise ValueError(scenario)
        p[s, [0, 1]], p[s, [2, 3]] = ns, ew
    return p * scale


def sample_arrivals(prof: np.ndarray, rng) -> np.ndarray:
    """Per-second Bernoulli arrivals, shape (SIM_SECONDS, 4). Mirrors SUMO flow `probability`."""
    per_s = np.repeat(prof / 3600.0, SEG, axis=0)
    return (rng.random(per_s.shape) < per_s).astype(int)
