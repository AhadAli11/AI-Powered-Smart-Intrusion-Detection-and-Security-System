"""SQLite storage (Python standard library, no install needed)."""
import sqlite3
from datetime import datetime

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    start_ts TEXT NOT NULL,
    end_ts TEXT NOT NULL,
    duration_s REAL,
    decision TEXT NOT NULL,
    pir_seen INTEGER,
    max_persons INTEGER,
    peak_confidence REAL,
    pre_path TEXT,
    raw_path TEXT,
    annotated_path TEXT
);
CREATE TABLE IF NOT EXISTS minute_stats (
    minute TEXT PRIMARY KEY,
    frames_analysed INTEGER,
    frames_with_person INTEGER,
    avg_inference_ms REAL
);
CREATE TABLE IF NOT EXISTS health_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    status TEXT NOT NULL
);
"""


class Database:
    def __init__(self, path="aipdd.db"):
        self.conn = sqlite3.connect(path)
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def insert_event(self, e: dict):
        self.conn.execute(
            """INSERT INTO events (start_ts,end_ts,duration_s,decision,pir_seen,
               max_persons,peak_confidence,pre_path,raw_path,annotated_path)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (e["start_ts"], e["end_ts"], e["duration_s"], e["decision"],
             int(e["pir_seen"]), e["max_persons"], e["peak_confidence"],
             e["pre_path"], e["raw_path"], e["annotated_path"]))
        self.conn.commit()

    def upsert_minute(self, minute, analysed, with_person, avg_ms):
        self.conn.execute(
            """INSERT INTO minute_stats VALUES (?,?,?,?)
               ON CONFLICT(minute) DO UPDATE SET
                 frames_analysed = frames_analysed + excluded.frames_analysed,
                 frames_with_person = frames_with_person + excluded.frames_with_person,
                 avg_inference_ms = excluded.avg_inference_ms""",
            (minute, analysed, with_person, avg_ms))
        self.conn.commit()

    def log_health(self, status):
        self.conn.execute("INSERT INTO health_log (ts,status) VALUES (?,?)",
                          (datetime.now().isoformat(timespec="seconds"), status))
        self.conn.commit()

    def close(self):
        self.conn.close()
