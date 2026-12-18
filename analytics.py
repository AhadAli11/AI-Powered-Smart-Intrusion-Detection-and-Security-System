"""Data loading, KPIs and charts for the dashboard (no Streamlit dependency)."""
import os
import sqlite3
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DECISION_COLORS = {"ALERT": "#d62728", "PERSON_ONLY": "#e08a00",
                   "MOTION_ONLY": "#6b7280", "NORMAL": "#2e8b57"}


def _connect(db_path):
    if not os.path.exists(db_path):
        return None
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)


def _query(db_path, sql, params=()):
    conn = _connect(db_path)
    if conn is None:
        return pd.DataFrame()
    try:
        return pd.read_sql_query(sql, conn, params=params)
    except Exception:       # tables not created yet
        return pd.DataFrame()
    finally:
        conn.close()


def load_events(db_path, since: datetime | None = None):
    df = _query(db_path, "SELECT * FROM events ORDER BY start_ts")
    if df.empty:
        return df
    df["start_ts"] = pd.to_datetime(df["start_ts"])
    df["end_ts"] = pd.to_datetime(df["end_ts"])
    if since is not None:
        df = df[df["start_ts"] >= since]
    return df.reset_index(drop=True)


def load_minute_stats(db_path, since: datetime | None = None):
    df = _query(db_path, "SELECT * FROM minute_stats ORDER BY minute")
    if df.empty:
        return df
    df["minute"] = pd.to_datetime(df["minute"])
    if since is not None:
        df = df[df["minute"] >= since]
    return df.reset_index(drop=True)


def load_health(db_path, limit=20):
    return _query(db_path, "SELECT ts, status FROM health_log ORDER BY id DESC LIMIT ?",
                  (limit,))


def compute_kpis(events, stats):
    k = {"events": 0, "alerts": 0, "person_only": 0, "avg_duration_s": 0.0,
         "frames_analysed": 0, "detection_rate_pct": 0.0}
    if not events.empty:
        k["events"] = len(events)
        k["alerts"] = int((events["decision"] == "ALERT").sum())
        k["person_only"] = int((events["decision"] == "PERSON_ONLY").sum())
        k["avg_duration_s"] = round(float(events["duration_s"].mean()), 1)
    if not stats.empty:
        k["frames_analysed"] = int(stats["frames_analysed"].sum())
        if k["frames_analysed"]:
            k["detection_rate_pct"] = round(
                float(100 * stats["frames_with_person"].sum() / k["frames_analysed"]), 1)
    return k


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)


def fig_events_per_hour(events):
    """Chart 1: events per hour, stacked by decision."""
    if events.empty:
        return None
    df = events.copy()
    df["hour"] = df["start_ts"].dt.floor("h")
    pivot = df.pivot_table(index="hour", columns="decision", values="id",
                           aggfunc="count", fill_value=0)
    full = pd.date_range(pivot.index.min(), pivot.index.max(), freq="h")
    pivot = pivot.reindex(full, fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 3.3))
    bottom = pd.Series(0, index=pivot.index)
    for decision in [c for c in ("ALERT", "PERSON_ONLY", "MOTION_ONLY") if c in pivot]:
        ax.bar(range(len(pivot)), pivot[decision], bottom=bottom.values,
               color=DECISION_COLORS[decision], label=decision, width=0.7)
        bottom = bottom + pivot[decision]
    step = max(1, len(pivot) // 10)
    ax.set_xticks(range(0, len(pivot), step))
    ax.set_xticklabels([t.strftime("%d %b %H:00") for t in pivot.index[::step]],
                       rotation=30, ha="right", fontsize=8)
    ax.yaxis.get_major_locator().set_params(integer=True)
    _style(ax, "Events per hour", "", "Events")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def fig_detection_trend(stats):
    """Chart 2: % of analysed frames containing a person, over time."""
    if stats.empty:
        return None
    df = stats.set_index("minute")[["frames_analysed", "frames_with_person"]]
    if len(df) > 240:
        df = df.resample("10min").sum()
    elif len(df) > 60:
        df = df.resample("5min").sum()
    df = df[df["frames_analysed"] > 0]
    rate = 100 * df["frames_with_person"] / df["frames_analysed"]
    fig, ax = plt.subplots(figsize=(7, 3.3))
    ax.plot(rate.index, rate.values, color="#2563eb", linewidth=2, marker="o", markersize=3)
    ax.fill_between(rate.index, rate.values, alpha=0.12, color="#2563eb")
    ax.set_ylim(0, 105)
    ax.tick_params(axis="x", rotation=30, labelsize=8)
    _style(ax, "Detection trend (frames with a person)", "", "% of frames")
    fig.tight_layout()
    return fig


def fig_decision_breakdown(events):
    """Chart 3: how many events per decision type."""
    if events.empty:
        return None
    counts = events["decision"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 3.3))
    ax.barh(counts.index, counts.values,
            color=[DECISION_COLORS.get(d, "#888") for d in counts.index])
    for i, v in enumerate(counts.values):
        ax.text(v, i, f" {v}", va="center", fontsize=9)
    ax.invert_yaxis()
    ax.xaxis.get_major_locator().set_params(integer=True)
    _style(ax, "Events by decision", "Events", "")
    ax.grid(axis="x", alpha=0.25)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig
