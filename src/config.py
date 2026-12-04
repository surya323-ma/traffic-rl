"""Shared constants and helpers."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUMO_DIR, MODELS, RESULTS = ROOT / "sumo", ROOT / "models", ROOT / "results"

SIM_SECONDS = 3600      # one episode = one simulated hour
DELTA = 5               # seconds between agent decisions
YELLOW = 3              # yellow time when switching
MIN_GREEN = 10          # minimum green before a switch is allowed
WINDOW = 30             # forecast window (seconds)
HISTORY = 6             # past windows the forecaster sees
SEG = 300               # demand changes every 5 minutes

ARMS = ["N", "S", "E", "W"]
AXIS = {"N": 0, "S": 0, "E": 1, "W": 1}          # 0 = north-south, 1 = east-west
OPPOSITE = {"N": "S", "S": "N", "E": "W", "W": "E"}
IN_LANES = [f"{a}2C_0" for a in ARMS]
TLS = "C"
SCENARIOS = ["balanced", "rush", "surge"]


def sumo_binary(name="sumo"):
    """Locate a SUMO binary (works with the pip package `eclipse-sumo`)."""
    if "SUMO_HOME" not in os.environ:
        try:
            import sumo
            os.environ["SUMO_HOME"] = sumo.SUMO_HOME
        except ImportError:
            pass
    import sumolib
    return sumolib.checkBinary(name)
