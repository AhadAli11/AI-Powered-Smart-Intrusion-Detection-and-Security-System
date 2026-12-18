"""AIPDD Streamlit dashboard.

Run from the project folder (while run_system.py is running in another window):
    python -m streamlit run dashboard.py
"""
import json
import os
import time
from datetime import datetime, timedelta

import matplotlib.pyplot as plt
import streamlit as st

import analytics as an

st.set_page_config(page_title="AIPDD Security Dashboard", layout="wide")

# ---------------- sidebar ----------------
st.sidebar.header("Settings")
db_path = st.sidebar.text_input("Database file", "aipdd.db")
live_dir = st.sidebar.text_input("Live folder", "live")
period = st.sidebar.selectbox("History range",
                              ["Last hour", "Last 24 hours", "Last 7 days", "All time"], index=1)
SINCE = {"Last hour": timedelta(hours=1), "Last 24 hours": timedelta(days=1),
         "Last 7 days": timedelta(days=7), "All time": None}[period]
since = datetime.now() - SINCE if SINCE else None

st.title("AI-Powered Smart Intrusion Detection")

STATE_STYLE = {"ALERT": st.error, "SYSTEM_FAULT": st.error,
               "MOTION_ONLY": st.warning, "PERSON_ONLY": st.warning,
               "NORMAL": st.success}


# ---------------- live monitoring ----------------
VIDEO_PORT = 8765   # must match LiveWriter(stream_port=...) in live.py


def video_embed():
    """Smooth live video: the browser plays the pipeline's MJPEG stream directly."""
    st.html(
        f'<img src="http://localhost:{VIDEO_PORT}/stream" alt="live camera" '
        f'style="width:100%;min-height:240px;display:block;border-radius:8px;'
        f'background:#111;object-fit:contain">')


@st.fragment(run_every=1)
def status_panel(live_dir):
    try:
        with open(os.path.join(live_dir, "status.json"), encoding="utf-8") as f:
            status = json.load(f)
        age = time.time() - status["ts"]
    except (OSError, ValueError, KeyError):
        status, age = None, None

    if status is None or age > 5:
        st.error("Pipeline not running (no recent data). "
                 "Start `python run_system.py <camera url>` in another window.")
        return
    STATE_STYLE.get(status["state"], st.info)(f"**{status['state']}**: {status['description']}")
    c1, c2 = st.columns(2)
    c1.metric(status.get("sensor_label", "Sensor"), "DETECTED" if status["pir"] else "none")
    c2.metric("Alarm (red LED)", "ON" if status["alarm"] else "off")
    c3, c4 = st.columns(2)
    c3.metric("Persons in frame", status["person_count"])
    c4.metric("Top confidence", f"{status['max_confidence']:.2f}")
    c5, c6 = st.columns(2)
    c5.metric("Camera / AI health", status["health"])
    c6.metric("Inference", f"{status['inference_ms']:.0f} ms")


st.subheader("Live monitoring")
left, right = st.columns([3, 2])
with left:
    video_embed()          # rendered once, outside any refreshing fragment
with right:
    status_panel(live_dir)


# ---------------- history panel (refreshes every 10 s) ----------------
@st.fragment(run_every=10)
def history_panel(db_path, since):
    events = an.load_events(db_path, since)
    stats = an.load_minute_stats(db_path, since)

    st.subheader("Activity summary")
    k = an.compute_kpis(events, stats)
    cols = st.columns(6)
    cols[0].metric("Events", k["events"])
    cols[1].metric("Alerts", k["alerts"])
    cols[2].metric("Person only", k["person_only"])
    cols[3].metric("Avg duration", f"{k['avg_duration_s']} s")
    cols[4].metric("Frames analysed", f"{k['frames_analysed']:,}")
    cols[5].metric("Frames with person", f"{k['detection_rate_pct']}%")

    st.subheader("Historical charts")
    c1, c2 = st.columns(2)
    for col, fig_fn, data, empty_msg in (
            (c1, an.fig_events_per_hour, events, "No events in this range yet."),
            (c2, an.fig_detection_trend, stats, "No detection statistics yet.")):
        with col:
            fig = fig_fn(data)
            if fig is None:
                st.info(empty_msg)
            else:
                st.pyplot(fig)
                plt.close(fig)
    fig = an.fig_decision_breakdown(events)
    if fig is not None:
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Events")
    if events.empty:
        st.info("No events recorded in this range.")
        return
    table = events.drop(columns=["pre_path", "raw_path", "annotated_path"]).iloc[::-1]
    st.dataframe(table, width="stretch", hide_index=True)
    st.download_button("Download events as CSV", events.to_csv(index=False),
                       "events.csv", "text/csv")

    st.subheader("Event viewer")
    recent = events.iloc[::-1].head(50)
    labels = {int(r.id): f"#{int(r.id)}  {r.start_ts:%d %b %H:%M:%S}  {r.decision}"
              for r in recent.itertuples()}
    chosen = st.selectbox("Choose an event", list(labels), format_func=labels.get)
    row = recent[recent["id"] == chosen].iloc[0]
    img_cols = st.columns(3)
    for col, key, caption in ((img_cols[0], "pre_path", "Just before"),
                              (img_cols[1], "raw_path", "Best frame (raw)"),
                              (img_cols[2], "annotated_path", "Best frame (detections)")):
        with col:
            p = row[key]
            if isinstance(p, str) and os.path.exists(p):
                st.image(p, caption=caption, width="stretch")
            else:
                st.caption(f"{caption}: image file not found")

    health = an.load_health(db_path)
    if not health.empty:
        with st.expander("System health log (latest 20)"):
            st.dataframe(health, width="stretch", hide_index=True)


history_panel(db_path, since)
