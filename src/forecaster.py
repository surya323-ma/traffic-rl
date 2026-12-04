"""LSTM demand forecaster: predicts arrivals in the next 30 s window per axis.

Inputs per step: [north-south count, east-west count, sin(time), cos(time)] for the last 6
windows. Only past data is used, so there is no leakage.
torch is imported lazily so the environment works without it when forecasting is off.
"""
import json
from collections import deque
import numpy as np
from .config import *
from .demand import profile, sample_arrivals

NORM = 20.0
PATH = MODELS / "forecaster.pt"


def _tod(t):
    a = 2 * np.pi * (t % SIM_SECONDS) / SIM_SECONDS
    return np.sin(a), np.cos(a)


def _build_model(hidden=32):
    import torch.nn as nn

    class DemandLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(4, hidden, batch_first=True)
            self.head = nn.Linear(hidden, 2)

        def forward(self, x):
            o, _ = self.lstm(x)
            return self.head(o[:, -1])
    return DemandLSTM()


class Forecaster:
    """Inference wrapper holding a rolling history (used inside the environment)."""

    def __init__(self, path=PATH):
        import torch
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run: python train_forecaster.py")
        self.model = _build_model()
        self.model.load_state_dict(torch.load(path, map_location="cpu"))
        self.model.eval()
        self.reset()

    def reset(self):
        self.hist = deque([np.zeros(4, np.float32)] * HISTORY, maxlen=HISTORY)

    def update(self, ns, ew, t_end):
        s, c = _tod(t_end)
        self.hist.append(np.array([ns / NORM, ew / NORM, s, c], np.float32))

    def predict(self):
        import torch
        with torch.no_grad():
            x = torch.tensor(np.stack(self.hist))[None]
            return (self.model(x)[0].numpy() * NORM).clip(min=0).astype(np.float32)


def make_dataset(episodes, seed):
    """Simulate arrival counts and cut sliding windows. Returns X (N,H,4), Y (N,2), normalised."""
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for _ in range(episodes):
        scn, scale = rng.choice(SCENARIOS), rng.uniform(0.85, 1.15)
        arr = sample_arrivals(profile(scn, scale), rng).reshape(-1, WINDOW, 4).sum(1)
        ax = np.stack([arr[:, 0] + arr[:, 1], arr[:, 2] + arr[:, 3]], 1)      # (120, 2)
        rows = [np.zeros(4, np.float32)] * HISTORY                              # zero padding, as in the env
        for k in range(len(ax)):
            X.append(np.stack(rows[-HISTORY:]))
            Y.append(ax[k] / NORM)
            s, c = _tod((k + 1) * WINDOW)
            rows.append(np.array([ax[k, 0] / NORM, ax[k, 1] / NORM, s, c], np.float32))
    return np.array(X, np.float32), np.array(Y, np.float32)


def train(episodes=500, epochs=30, seed=0):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    X, Y = make_dataset(episodes, seed)
    Xv, Yv = make_dataset(100, seed + 1)
    model, opt, loss_fn = _build_model(), None, nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    Xt, Yt, Xvt, Yvt = map(torch.tensor, (X, Y, Xv, Yv))
    for ep in range(epochs):
        model.train()
        for idx in torch.randperm(len(Xt)).split(256):
            opt.zero_grad()
            loss_fn(model(Xt[idx]), Yt[idx]).backward()
            opt.step()
        if ep % 5 == 4 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                mae = (model(Xvt) - Yvt).abs().mean().item() * NORM
            print(f"epoch {ep+1:3d}  val MAE {mae:.3f} vehicles/window")
    model.eval()
    with torch.no_grad():
        pred = model(Xvt).numpy() * NORM
    true = Yv * NORM
    persist = Xv[:, -1, :2] * NORM                       # "same as last window"
    mean_b = np.tile((Y * NORM).mean(0), (len(Yv), 1))
    m = {"lstm_mae": float(np.abs(pred - true).mean()), "persistence_mae": float(np.abs(persist - true).mean()),
         "mean_mae": float(np.abs(mean_b - true).mean())}
    MODELS.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
    torch.save(model.state_dict(), PATH)
    (MODELS / "forecaster_metrics.json").write_text(json.dumps(m, indent=2))
    n = SIM_SECONDS // WINDOW
    np.savez(RESULTS / "forecast_sample.npz", true=true[:n], lstm=pred[:n], persistence=persist[:n])
    print(json.dumps(m, indent=2))
