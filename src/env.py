"""Gymnasium environment: one SUMO intersection, two-phase signal (north-south / east-west)."""
import os, tempfile, uuid
import xml.etree.ElementTree as ET
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from .config import *
from .demand import profile
from .network import ensure_network, write_routes


class TrafficEnv(gym.Env):
    """Action: 0 = keep phase, 1 = switch (ignored before MIN_GREEN).
    Observation: queue + vehicle count per arm, phase one-hot, time in phase, [forecast NS, EW].
    Reward: -(average queued vehicles)/20, minus a small penalty per switch."""

    def __init__(self, scenario=None, use_forecast=False, randomize=True, gui=False):
        super().__init__()
        assert DELTA >= YELLOW
        self.scenario, self.use_forecast, self.randomize, self.gui = scenario, use_forecast, randomize, gui
        self.net = ensure_network()
        self.fc_model = None
        if use_forecast:
            from .forecaster import Forecaster
            self.fc_model = Forecaster()
        self.observation_space = spaces.Box(0.0, 3.0, (11 + (2 if use_forecast else 0),), np.float32)
        self.action_space = spaces.Discrete(2)
        self.conn, self.label = None, f"env-{uuid.uuid4().hex[:8]}"
        self.tmp = tempfile.mkdtemp(prefix="trafficrl-")
        self.tripfile = os.path.join(self.tmp, "trips.xml")

    # ---- SUMO plumbing -------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.close()
        options = options or {}
        scn = options.get("scenario") or self.scenario or str(self.np_random.choice(SCENARIOS))
        scale = float(self.np_random.uniform(0.85, 1.15)) if self.randomize else 1.0
        sim_seed = int(self.np_random.integers(1, 10**6))
        routes = os.path.join(self.tmp, "routes.rou.xml")
        write_routes(routes, profile(scn, scale))
        import traci
        cmd = [sumo_binary("sumo-gui" if self.gui else "sumo"), "-n", str(self.net), "-r", routes,
               "--seed", str(sim_seed), "--no-step-log", "true", "--no-warnings", "true",
               "--tripinfo-output", self.tripfile, "--time-to-teleport", "-1"]
        traci.start(cmd, label=self.label)
        self.conn = traci.getConnection(self.label)
        links = self.conn.trafficlight.getControlledLinks(TLS)
        axes = [AXIS[l[0][0].split("2")[0]] for l in links]
        self.green = ["".join("G" if a == k else "r" for a in axes) for k in (0, 1)]
        self.yellow = ["".join("y" if a == k else "r" for a in axes) for k in (0, 1)]
        self.conn.trafficlight.setRedYellowGreenState(TLS, self.green[0])
        self.t = self.phase = self.tin = self.qsec = self.departed = 0
        self.win = [0, 0]
        if self.fc_model:
            self.fc_model.reset()
            self.fc = self.fc_model.predict()
        else:
            self.fc = np.zeros(2, np.float32)
        return self._obs(), {"scenario": scn, "scale": scale}

    def _advance(self, n):
        c, q_sum = self.conn, 0
        for _ in range(n):
            c.simulationStep()
            self.t += 1
            q_sum += self.total_queue()
            ids = c.simulation.getDepartedIDList()
            self.departed += len(ids)
            for v in ids:
                self.win[AXIS[v[0]]] += 1
            if self.t % WINDOW == 0:
                if self.fc_model:
                    self.fc_model.update(self.win[0], self.win[1], self.t)
                    self.fc = self.fc_model.predict()
                self.win = [0, 0]
        self.qsec += q_sum
        return q_sum

    def step(self, action):
        tl, switched = self.conn.trafficlight, False
        if int(action) == 1 and self.tin >= MIN_GREEN:
            tl.setRedYellowGreenState(TLS, self.yellow[self.phase])
            q = self._advance(YELLOW)
            self.phase ^= 1
            tl.setRedYellowGreenState(TLS, self.green[self.phase])
            q += self._advance(DELTA - YELLOW)
            self.tin, switched = DELTA - YELLOW, True
        else:
            q = self._advance(DELTA)
            self.tin += DELTA
        reward = -q / (DELTA * 20.0) - (0.05 if switched else 0.0)
        info = {"t": self.t, "queue": self.total_queue(), "phase": self.phase}
        return self._obs(), reward, False, self.t >= SIM_SECONDS, info

    # ---- observations / helpers ---------------------------------------
    def total_queue(self):
        return sum(self.conn.lane.getLastStepHaltingNumber(l) for l in IN_LANES)

    def queues_by_phase(self):
        """(queue on the axis that is green, queue on the axis that is red)."""
        q = [self.conn.lane.getLastStepHaltingNumber(l) for l in IN_LANES]
        ax = [q[0] + q[1], q[2] + q[3]]
        return ax[self.phase], ax[self.phase ^ 1]

    def _obs(self):
        c = self.conn.lane
        q = [c.getLastStepHaltingNumber(l) / 20 for l in IN_LANES]
        n = [c.getLastStepVehicleNumber(l) / 30 for l in IN_LANES]
        o = q + n + [self.phase == 0, self.phase == 1, min(self.tin, 60) / 60]
        if self.use_forecast:
            o += list(self.fc / 20)
        return np.clip(np.array(o, np.float32), 0, 3)

    def close(self):
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None

    def metrics(self):
        """Call after close(). Queue metrics cover all cars; travel time covers cars that finished."""
        trips = ET.parse(self.tripfile).getroot().findall("tripinfo")
        dur = [float(t.get("duration")) for t in trips]
        return {"avg_queue": self.qsec / max(1, self.t),
                "avg_wait": self.qsec / max(1, self.departed),     # queued seconds per vehicle
                "avg_travel": float(np.mean(dur)) if dur else float("nan"),
                "throughput": len(trips)}
