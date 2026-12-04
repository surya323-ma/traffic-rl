# Adaptive Traffic AI: RL signal control with demand forecasting

A PPO (or DQN) agent controls a traffic light in the SUMO simulator. A PyTorch LSTM forecasts incoming
traffic and feeds that prediction into the agent's state, so it can anticipate rush hours instead of only reacting.
Results are compared against fixed-time, queue-actuated and max-pressure baselines in a Streamlit dashboard.

```
traffic-rl/
├── src/
│   ├── config.py       constants, SUMO binary lookup
│   ├── demand.py       time-varying demand: balanced, rush (direction flips), surge
│   ├── network.py      builds the 4-way SUMO network and route files
│   ├── forecaster.py   LSTM forecaster (train + inference wrapper)
│   ├── env.py          Gymnasium environment around SUMO (TraCI)
│   ├── controllers.py  baselines + agent loader
│   └── runner.py       run one controller on one scenario
├── train_forecaster.py   step 1
├── train_agent.py        step 2 (--algo ppo|dqn, --forecast)
├── evaluate.py           step 3 -> results/results.csv, results/comparison.png
├── app.py                Streamlit dashboard
└── run_all.sh            everything in order
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                         # includes SUMO via the eclipse-sumo wheel
```
If you installed SUMO yourself (apt, brew, or the Windows installer), set `SUMO_HOME` and skip the wheel.

## Run
```bash
python train_forecaster.py                    # ~1 min on CPU, prints validation error
python train_agent.py --algo ppo              # agent without forecast
python train_agent.py --algo ppo --forecast   # agent with LSTM forecast in its state
python evaluate.py --episodes 5               # fills results/
streamlit run app.py
```
Watch it live in SUMO's GUI by creating `TrafficEnv(gui=True)` in a short script.

## Design
| Part | Choice |
|---|---|
| State | queue + count per arm, phase, time in phase, forecast (NS, EW) |
| Action | keep / switch (10 s min green, 3 s yellow), decision every 5 s |
| Reward | negative average queue, small switching penalty |
| Scenarios | balanced, rush hour (peak flips direction), sudden east-west surge; demand scale randomised 0.85-1.15 in training |
| Evaluation | unseen seeds, identical traffic for every controller; avg wait per vehicle, queue, travel time, throughput |

Notes on metrics: "average wait" is queued vehicle-seconds divided by vehicles inserted, so cars stuck in a
jam still count. Travel time only covers vehicles that finished, so read it together with throughput.

## Your results (fill in after running)
| Controller | Avg wait (s) | vs fixed |
|---|---|---|
| Fixed-time | | |
| Queue-actuated | | |
| PPO (no forecast) | | |
| PPO + LSTM forecast | | |

## Resume line
> Built a PPO traffic-signal controller in SUMO with an LSTM demand forecaster in its state; cut average vehicle waiting time by **X%** versus fixed-time control across rush-hour and surge scenarios (Python, PyTorch, Stable-Baselines3, SUMO, Streamlit).

## Troubleshooting
- `sumolib.checkBinary` fails: set `SUMO_HOME`, or `pip install eclipse-sumo`.
- Agent learns nothing: train longer (`--timesteps 400000`), check the reward curve in the SB3 log.
- Forecast agent errors on start: run `train_forecaster.py` first.
- Do not compare agents on training seeds; `evaluate.py` already uses separate ones.

## Ideas to extend
2x2 grid with multi-agent control, protected left turns, emergency-vehicle priority, real traffic counts (e.g. METR-LA) for the forecaster, a reward that includes fairness.

---

## Deployment

### 1. Push to GitHub
```bash
./push_to_github.sh adaptive-traffic-ai      # uses the GitHub CLI if installed
```
Without `gh`: create an empty repo on github.com, then
`git remote add origin https://github.com/<you>/adaptive-traffic-ai.git && git push -u origin main`.

GitHub Actions (`.github/workflows/ci.yml`) then runs on every push and pull request: install, compile check, and
`pytest` (demand generator + a real SUMO episode).

### 2. Deploy on Render (lite mode, free plan)
1. Render dashboard: **New + > Blueprint**, pick your repo. Render reads `render.yaml`.
2. It builds from `requirements-deploy.txt` and starts Streamlit with a health check on `/_stcore/health`.
3. `autoDeployTrigger: checksPass` means each push deploys only after the GitHub CI is green.
   If Render rejects that key on your account, change it to `autoDeploy: true`.

Lite mode shows the results, forecaster charts and live SUMO comparisons of the **baselines**. Free instances sleep
after inactivity, so the first visit takes about a minute.

**Before deploying, train locally and commit the outputs** so the dashboard shows your real numbers:
```bash
./run_all.sh            # or the individual steps in "Run"
git add models results && git commit -m "Add trained models and results" && git push
```
The repo currently ships baseline-only results in `results/` so the dashboard is not empty; `evaluate.py` overwrites them.

### 3. Full deployment (trained agents live in the dashboard)
PyTorch needs about 2 GB RAM. Use the `Dockerfile`:
- Render: edit `render.yaml` to `runtime: docker`, remove `buildCommand`/`startCommand`, set `plan: standard`.
- Or anywhere with Docker: `docker build -t traffic-ai . && docker run -p 8501:8501 traffic-ai`.

### 4. Manual redeploy from GitHub
Render service > Settings > **Deploy Hook**, copy the URL, add it as the repo secret `RENDER_DEPLOY_HOOK_URL`
(Settings > Secrets and variables > Actions). Then Actions > CI > **Run workflow** redeploys on demand.

### Alternative: Streamlit Community Cloud (free, no sleep config)
share.streamlit.io > New app > repo, branch `main`, file `app.py`, and set the requirements file to
`requirements-deploy.txt`.
