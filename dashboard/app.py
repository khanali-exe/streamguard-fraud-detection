"""Streamlit dashboard for StreamGuard.

Run from the project root::

    streamlit run dashboard/app.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
EVENTS_PATH = ROOT / "data" / "streams.parquet"
FLAGGED_PATH = ROOT / "output" / "flagged_users.csv"

st.set_page_config(page_title="StreamGuard", layout="wide", page_icon=":shield:")


@st.cache_data
def load_events() -> pd.DataFrame:
    return pd.read_parquet(EVENTS_PATH)


@st.cache_data
def load_flagged() -> pd.DataFrame:
    return pd.read_csv(FLAGGED_PATH)


# --------------------------------------------------------------------------- #
st.title("StreamGuard — Streaming Abuse Detection")
st.caption("Synthetic data. Detectors run unsupervised over per-user behaviour.")

if not EVENTS_PATH.exists() or not FLAGGED_PATH.exists():
    st.error(
        "Data or pipeline output missing. From the project root run:\n\n"
        "    python -m data.generate_data\n"
        "    python -m src.pipeline"
    )
    st.stop()

events = load_events()
flagged = load_flagged()

total_users = events["user_id"].nunique()
flagged_users = flagged["user_id"].nunique()

# --- top metrics ----------------------------------------------------------- #
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total streams", f"{len(events):,}")
c2.metric("Total users", f"{total_users:,}")
c3.metric("Flagged users", f"{flagged_users:,}")
c4.metric("Fraud rate", f"{flagged_users / total_users:.1%}")

# --- detections by method -------------------------------------------------- #
st.subheader("Detections by method")
by_method = (
    flagged.groupby("detection_method")["user_id"]
    .nunique()
    .sort_values(ascending=False)
)
st.bar_chart(by_method)

# --- flagged users table --------------------------------------------------- #
st.subheader("Flagged users")
methods = sorted(flagged["detection_method"].unique())
selected_methods = st.multiselect("Filter by detector", methods, default=methods)
min_conf = st.slider("Minimum confidence", 0.0, 1.0, 0.0, 0.05)

view = flagged[
    flagged["detection_method"].isin(selected_methods)
    & (flagged["confidence_score"] >= min_conf)
].sort_values("confidence_score", ascending=False)
st.dataframe(view, height=320, use_container_width=True)

# --- user drill-down ------------------------------------------------------- #
st.subheader("User drill-down")
user_options = view["user_id"].unique().tolist() or events["user_id"].unique().tolist()[:200]
chosen_user = st.selectbox("Pick a user", user_options)

if chosen_user:
    user_events = events[events["user_id"] == chosen_user].sort_values("timestamp")
    user_flags = flagged[flagged["user_id"] == chosen_user]

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Total streams", f"{len(user_events):,}")
    d2.metric("Unique tracks", f"{user_events['track_id'].nunique():,}")
    d3.metric("Countries", f"{user_events['country'].nunique():,}")
    d4.metric("Avg play (sec)", f"{user_events['play_duration_sec'].mean():.0f}")

    if not user_flags.empty:
        st.markdown("**Detection reasons:**")
        st.dataframe(user_flags[["detection_method", "reason", "confidence_score"]],
                     use_container_width=True)

    st.markdown("**Stream history (last 200 events):**")
    cols = ["timestamp", "track_id", "artist_id", "play_duration_sec",
            "track_length_sec", "country", "device_type", "ip_address"]
    st.dataframe(user_events[cols].tail(200), use_container_width=True, height=400)

    st.markdown("**Plays per day:**")
    plays_per_day = (user_events.set_index("timestamp")
                                 .resample("D").size().rename("plays"))
    st.line_chart(plays_per_day)
