import json
import sqlite3
from pathlib import Path
from datetime import datetime, timezone


DB_PATH = str(Path(__file__).resolve().parent.parent / "web_storage" / "app.db")


def connect():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize():
    with connect() as connection:
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY,
                track_id TEXT UNIQUE NOT NULL,
                filename TEXT NOT NULL,
                genre_routing TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY,
                track_id TEXT NOT NULL,
                rating INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
                comment TEXT DEFAULT '',
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS presets (
                id INTEGER PRIMARY KEY,
                name TEXT UNIQUE NOT NULL,
                eq_low REAL NOT NULL,
                eq_mid REAL NOT NULL,
                eq_high REAL NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                tier TEXT NOT NULL DEFAULT 'free',
                is_admin INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS usage (
                user_id INTEGER NOT NULL,
                month TEXT NOT NULL,
                tracks_processed INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (user_id, month)
            );
            CREATE TABLE IF NOT EXISTS subscriptions (
                id INTEGER PRIMARY KEY,
                user_id INTEGER NOT NULL,
                tier TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                provider_id TEXT,
                created_at TEXT NOT NULL
            );
        """)


def add_history(track_id, filename, ratios):
    with connect() as connection:
        connection.execute(
            "INSERT OR REPLACE INTO history(track_id, filename, genre_routing, created_at) VALUES (?, ?, ?, ?)",
            (track_id, filename, json.dumps(ratios), datetime.now(timezone.utc).isoformat()),
        )


def add_feedback(track_id, rating, comment):
    with connect() as connection:
        connection.execute(
            "INSERT INTO feedback(track_id, rating, comment, created_at) VALUES (?, ?, ?, ?)",
            (track_id, rating, comment, datetime.now(timezone.utc).isoformat()),
        )


def recent_history(limit=20):
    with connect() as connection:
        return [dict(row) for row in connection.execute(
            "SELECT * FROM history ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()]


def positive_feedback():
    with connect() as connection:
        return [dict(row) for row in connection.execute(
            "SELECT feedback.*, history.filename FROM feedback "
            "LEFT JOIN history ON history.track_id = feedback.track_id "
            "WHERE feedback.rating >= 4 ORDER BY feedback.id"
        ).fetchall()]


def add_preset(name, eq_low, eq_mid, eq_high):
    with connect() as connection:
        cursor = connection.execute(
            "INSERT OR REPLACE INTO presets(name, eq_low, eq_mid, eq_high, created_at) VALUES (?, ?, ?, ?, ?)",
            (name, eq_low, eq_mid, eq_high, datetime.now(timezone.utc).isoformat()),
        )
        return cursor.lastrowid


def list_presets():
    with connect() as connection:
        return [dict(row) for row in connection.execute("SELECT * FROM presets ORDER BY name").fetchall()]


def get_preset(preset_id):
    with connect() as connection:
        row = connection.execute("SELECT * FROM presets WHERE id = ?", (preset_id,)).fetchone()
        return dict(row) if row else None


def create_user(email, password_hash, is_admin=False):
    with connect() as connection:
        cursor = connection.execute(
            "INSERT INTO users(email, password_hash, is_admin, created_at) VALUES (?, ?, ?, ?)",
            (email, password_hash, int(is_admin), datetime.now(timezone.utc).isoformat()),
        )
        return cursor.lastrowid


def get_user(email):
    with connect() as connection:
        row = connection.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        return dict(row) if row else None


def has_users():
    with connect() as connection:
        return connection.execute("SELECT 1 FROM users LIMIT 1").fetchone() is not None


def get_user_by_id(user_id):
    with connect() as connection:
        row = connection.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return dict(row) if row else None


def get_usage(user_id, month):
    with connect() as connection:
        row = connection.execute("SELECT * FROM usage WHERE user_id = ? AND month = ?", (user_id, month)).fetchone()
        return dict(row) if row else {"tracks_processed": 0}


def increment_usage(user_id, month):
    with connect() as connection:
        connection.execute(
            "INSERT INTO usage(user_id, month, tracks_processed) VALUES (?, ?, 1) "
            "ON CONFLICT(user_id, month) DO UPDATE SET tracks_processed = tracks_processed + 1",
            (user_id, month),
        )


def set_subscription(user_id, tier, provider_id=None):
    with connect() as connection:
        connection.execute("UPDATE users SET tier = ? WHERE id = ?", (tier, user_id))
        connection.execute(
            "INSERT INTO subscriptions(user_id, tier, provider_id, created_at) VALUES (?, ?, ?, ?)",
            (user_id, tier, provider_id, datetime.now(timezone.utc).isoformat()),
        )


def admin_stats():
    with connect() as connection:
        users = connection.execute("SELECT COUNT(*) AS count FROM users").fetchone()["count"]
        tracks = connection.execute("SELECT COUNT(*) AS count FROM history").fetchone()["count"]
        feedback = connection.execute("SELECT AVG(rating) AS average FROM feedback").fetchone()["average"]
        tiers = [dict(row) for row in connection.execute("SELECT tier, COUNT(*) AS count FROM users GROUP BY tier").fetchall()]
        return {"users": users, "tracks_processed": tracks, "average_feedback": feedback, "tiers": tiers}