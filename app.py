"""Streamlit dashboard:  streamlit run app.py"""
import json
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from src.config import MODELS, RESULTS, SCENARIOS
from src.controllers import available, label
from src.runner import run_one

st.set_page_config(page_title="Adaptive Traffic AI", page_icon="🚦", layout="wide")
st.markdown("<style>.block-container{max-width:1100px;padding-top:2rem}"
            "[data-testid=stMetric]{background:rgba(128,128,128,.08);padding:12px 16px;border-radius:12px}</style>",
            unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def cached_run(name, scn, seed):
    return run_one(name, scn, seed, record=True)


st.title("🚦 Adaptive Traffic AI")
st.caption("Reinforcement learning signal control in SUMO, with an LSTM demand forecaster feeding the agent’s state.")
t_res, t_fc, t_live, t_about = st.tabs(["Results", "Forecaster", "Live comparison", "About"])

with t_res:
    f = RESULTS / "results.csv"
    if not f.exists():
        st.info("No results yet. Run `python evaluate.py` after training.")
    else:
        df = pd.read_csv(f)
        overall = df.groupby("controller")[["avg_wait", "avg_travel", "throughput"]].mean()
        best = overall["avg_wait"].idxmin()
        delta = (overall.loc[best, "avg_wait"] / overall.loc["fixed", "avg_wait"] - 1) * 100
        c1, c2, c3 = st.columns(3)
        c1.metric("Best controller", label(best))
        c2.metric("Avg wait per vehicle", f"{overall.loc[best, 'avg_wait']:.1f} s", f"{delta:.0f}% vs fixed-time", delta_color="inverse")
        c3.metric("Avg travel time", f"{overall.loc[best, 'avg_travel']:.0f} s")
        d = df.assign(controller=df.controller.map(label))
        st.altair_chart(alt.Chart(d).mark_bar().encode(
            x=alt.X("scenario:N", title=None), xOffset="controller:N",
            y=alt.Y("avg_wait:Q", title="Average wait per vehicle (s)"),
            color=alt.Color("controller:N", title=None), tooltip=["controller", "scenario", alt.Tooltip("avg_wait:Q", format=".1f")]
        ).properties(height=340), use_container_width=True)
        st.dataframe(d.round(1), use_container_width=True, hide_index=True)

with t_fc:
    m = MODELS / "forecaster_metrics.json"
    if not m.exists():
        st.info("Train the forecaster first: `python train_forecaster.py`.")
    else:
        mt = json.loads(m.read_text())
        c1, c2, c3 = st.columns(3)
        c1.metric("LSTM error", f"{mt['lstm_mae']:.2f} veh/window")
        c2.metric("“Same as last window”", f"{mt['persistence_mae']:.2f} veh/window")
        c3.metric("Improvement", f"{(1 - mt['lstm_mae'] / mt['persistence_mae']) * 100:.0f}%")
        s = np.load(RESULTS / "forecast_sample.npz")
        st.line_chart(pd.DataFrame({"Actual": s["true"].sum(1), "LSTM": s["lstm"].sum(1),
                                    "Last window": s["persistence"].sum(1)}))
        st.caption("Vehicles arriving per 30 s window (both axes) on a held-out simulated hour.")

with t_live:
    names = available()
    if not any(n.endswith(("base", "forecast")) for n in names):
        st.caption("Running in lite mode: baselines only. Trained agents appear here when torch, "
                   "stable-baselines3 and models/*.zip are present (see the Docker deployment).")
    c1, c2, c3 = st.columns(3)
    pick = c1.selectbox("Controller", names, index=min(len(names) - 1, 3), format_func=label)
    scn = c2.selectbox("Scenario", SCENARIOS, index=1)
    seed = c3.number_input("Seed", 0, 9999, 7)
    if st.button("Run simulation", type="primary"):
        with st.spinner("Running SUMO…"):
            m1, r1 = cached_run(pick, scn, int(seed))
            m0, r0 = cached_run("fixed", scn, int(seed))
        a, b = st.columns(2)
        a.metric(label(pick) + " · avg wait", f"{m1['avg_wait']:.1f} s", f"{(m1['avg_wait']/m0['avg_wait']-1)*100:.0f}% vs fixed", delta_color="inverse")
        b.metric("Fixed-time · avg wait", f"{m0['avg_wait']:.1f} s")
        st.line_chart(pd.DataFrame({label(pick): [r["queue"] for r in r1], "Fixed-time (30 s)": [r["queue"] for r in r0]},
                                   index=[r["t"] for r in r1]))
        st.caption("Queued vehicles over the simulated hour (same traffic for both controllers).")

with t_about:
    st.markdown("""
**State:** queue and vehicle count per approach, current phase, time in phase, forecast of arrivals.  
**Action:** keep or switch the phase (10 s minimum green, 3 s yellow).  
**Reward:** negative average queue, with a small penalty for switching.  
**Forecaster:** LSTM over the last six 30-second windows plus time of day; uses only past data.  
**Baselines:** fixed-time, queue-actuated, max-pressure rule, and the agent without forecast.
""")
