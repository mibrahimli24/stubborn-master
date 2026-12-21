"""Mastering history and listener feedback."""
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "web_storage" / "app.db"


def _connect():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize():
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    with closing(_connect()) as connection, connection:
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS masters (
                id INTEGER PRIMARY KEY,
                track_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                detected_genre TEXT,
                selected_genre TEXT,
                loudness_before REAL NOT NULL,
                loudness_after REAL NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY,
                track_id TEXT NOT NULL,
                rating INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
                comment TEXT DEFAULT '',
                created_at TEXT NOT NULL
            );
        """)


def _insert(statement, values):
    with closing(_connect()) as connection, connection:
        connection.execute(statement, (*values, datetime.now(timezone.utc).isoformat()))


def add_master(track_id, filename, detected, selected, before, after):
    _insert("INSERT INTO masters(track_id, filename, detected_genre, selected_genre, loudness_before, loudness_after, "
            "created_at) VALUES (?, ?, ?, ?, ?, ?, ?)", (track_id, filename, detected, selected, before, after))


def add_feedback(track_id, rating, comment):
    _insert("INSERT INTO feedback(track_id, rating, comment, created_at) VALUES (?, ?, ?, ?)", (track_id, rating, comment))


def recent_masters(limit):
    with closing(_connect()) as connection:
        return [dict(row) for row in connection.execute("SELECT * FROM masters ORDER BY id DESC LIMIT ?", (limit,))]
