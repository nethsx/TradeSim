"""Local account storage and one-time claim codes for pre-login portfolios."""

import argparse
from contextlib import contextmanager
import hashlib
import hmac
from pathlib import Path
import re
import secrets
import sqlite3

from gui import state


@contextmanager
def _database():
    folder = Path(state.SAVE_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(folder / "accounts.sqlite3")
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS accounts (
                username TEXT PRIMARY KEY COLLATE NOCASE,
                profile TEXT NOT NULL UNIQUE COLLATE NOCASE,
                salt BLOB NOT NULL,
                password_hash BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS claims (
                profile TEXT PRIMARY KEY COLLATE NOCASE,
                code_hash BLOB NOT NULL UNIQUE
            );
            CREATE TABLE IF NOT EXISTS dashboard_owner (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                profile TEXT NOT NULL REFERENCES accounts(profile)
            );
            CREATE TABLE IF NOT EXISTS owner_invite (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                code_hash BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS preferences (
                profile TEXT PRIMARY KEY REFERENCES accounts(profile),
                dark INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS forecasts (
                id INTEGER PRIMARY KEY,
                profile TEXT NOT NULL REFERENCES accounts(profile),
                symbol TEXT NOT NULL,
                start TEXT NOT NULL,
                end TEXT NOT NULL,
                target TEXT NOT NULL,
                last_date TEXT NOT NULL,
                last_close REAL NOT NULL,
                low REAL NOT NULL,
                median REAL NOT NULL,
                high REAL NOT NULL,
                saved_at TEXT DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(profile, symbol, start, end, target, last_date, last_close, low, median, high)
            );
        """)
        # Older accounts have close-only forecasts. Keep them readable.
        columns = {"open_low": "REAL", "open_median": "REAL", "open_high": "REAL",
                   "actual_open": "REAL", "actual_close": "REAL", "verified_at": "TEXT"}
        existing = {row[1] for row in connection.execute("PRAGMA table_info(forecasts)")}
        if columns.keys() - existing:
            connection.execute("BEGIN IMMEDIATE")
            existing = {row[1] for row in connection.execute("PRAGMA table_info(forecasts)")}
            for name, kind in columns.items():
                if name not in existing:
                    connection.execute(f"ALTER TABLE forecasts ADD COLUMN {name} {kind}")
            connection.commit()
        with connection:
            yield connection
    finally:
        connection.close()


def create_owner_invite():
    """Issue a single-use setup code from the local command line."""
    code = secrets.token_urlsafe(24)
    with _database() as db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM dashboard_owner").fetchone():
            raise ValueError("An owner account already exists.")
        db.execute("INSERT OR REPLACE INTO owner_invite VALUES (1, ?)", (_code_hash(code),))
    return code


def is_owner(account):
    if not account or len(account) != 2:
        return False
    with _database() as db:
        return db.execute("""
            SELECT 1 FROM dashboard_owner JOIN accounts USING(profile)
            WHERE accounts.username=? AND accounts.profile=?
        """, account).fetchone() is not None


def dark_preference(profile):
    with _database() as db:
        row = db.execute("SELECT dark FROM preferences WHERE profile=?", (profile,)).fetchone()
    return bool(row[0]) if row else True


def save_theme(profile, dark):
    with _database() as db:
        db.execute("INSERT INTO preferences VALUES (?, ?) ON CONFLICT(profile) DO UPDATE SET dark=excluded.dark",
                   (profile, dark))


def save_forecast(profile, inputs, estimate, actual=None):
    actual = actual or {}
    with _database() as db:
        db.execute("""
            INSERT INTO forecasts (profile, symbol, start, end, target, last_date, last_close, low, median, high,
                                   open_low, open_median, open_high, actual_open, actual_close, verified_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CASE WHEN ? THEN CURRENT_TIMESTAMP END)
            ON CONFLICT DO UPDATE SET saved_at=CURRENT_TIMESTAMP,
                open_low=COALESCE(excluded.open_low, forecasts.open_low),
                open_median=COALESCE(excluded.open_median, forecasts.open_median),
                open_high=COALESCE(excluded.open_high, forecasts.open_high),
                actual_open=COALESCE(excluded.actual_open, forecasts.actual_open),
                actual_close=COALESCE(excluded.actual_close, forecasts.actual_close),
                verified_at=COALESCE(excluded.verified_at, forecasts.verified_at)
        """, (profile, inputs["symbol"], inputs["start"], inputs["end"], inputs["target"],
              estimate["last_date"].isoformat(), float(estimate["last_close"]),
              float(estimate["low"]), float(estimate["median"]), float(estimate["high"]),
              estimate.get("open_low"), estimate.get("open_median"), estimate.get("open_high"),
              actual.get("open"), actual.get("close"), bool(actual)))


def verify_saved(profile, record_id, actual):
    with _database() as db:
        changed = db.execute("""UPDATE forecasts SET actual_open=?, actual_close=?, verified_at=CURRENT_TIMESTAMP
                                WHERE id=? AND profile=?""", (actual["open"], actual["close"], record_id, profile))
        if changed.rowcount != 1:
            raise ValueError("Saved prediction unavailable.")


def saved_forecasts(profile):
    with _database() as db:
        db.row_factory = sqlite3.Row
        return db.execute("SELECT * FROM forecasts WHERE profile=? ORDER BY saved_at DESC, id DESC",
                          (profile,)).fetchall()


def _hash_password(password, salt):
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**17, r=8, p=1, maxmem=192 * 1024**2)


def _code_hash(code):
    return hashlib.sha256(code.encode("utf-8")).digest()


def register(username, password, claim_code="", *, owner_code=None):
    username = username.strip()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{3,32}", username):
        raise ValueError("Use 3–32 letters, digits, underscores or hyphens for your username.")
    if not 10 <= len(password) <= 128:
        raise ValueError("Use a password between 10 and 128 characters.")
    salt = secrets.token_bytes(16)
    password_hash = _hash_password(password, salt)
    profile = f"account_{secrets.token_hex(16)}"
    with _database() as db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM accounts WHERE username = ?", (username,)).fetchone():
            raise ValueError("That username is already in use.")
        if owner_code is not None:
            if claim_code or not db.execute("DELETE FROM owner_invite WHERE code_hash=?",
                                            (_code_hash(owner_code),)).rowcount:
                raise ValueError("Invalid or already used setup code.")
        elif claim_code:
            claim = db.execute("SELECT profile FROM claims WHERE code_hash = ?", (_code_hash(claim_code),)).fetchone()
            if claim is None or not _portfolio_path(claim[0]).is_file():
                raise ValueError("That portfolio claim code is invalid or has already been used.")
            profile = claim[0]
            db.execute("DELETE FROM claims WHERE profile = ?", (profile,))
        db.execute("INSERT INTO accounts VALUES (?, ?, ?, ?)", (username, profile, salt, password_hash))
        if owner_code is not None:
            db.execute("INSERT INTO dashboard_owner VALUES (1, ?)", (profile,))
    return username, profile


def authenticate(username, password):
    if not 1 <= len(password) <= 128:
        return None
    with _database() as db:
        row = db.execute(
            "SELECT username, profile, salt, password_hash FROM accounts WHERE username = ?",
            (username.strip(),),
        ).fetchone()
    salt = row[2] if row else bytes(16)
    candidate = _hash_password(password, salt)
    if row and hmac.compare_digest(row[3], candidate):
        return row[:2]
    return None


def _portfolio_path(profile):
    name = "portfolio.json" if profile == "default" else f"portfolio_{profile}.json"
    return Path(state.SAVE_DIR) / name


def create_claim(profile):
    profile = state.validate_session_id(profile)
    if not _portfolio_path(profile).is_file():
        raise ValueError(f"No saved portfolio exists for '{profile}'.")
    code = secrets.token_urlsafe(24)
    with _database() as db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM accounts WHERE profile = ?", (profile,)).fetchone():
            raise ValueError("This portfolio is already linked to an account.")
        db.execute("INSERT OR REPLACE INTO claims VALUES (?, ?)", (profile, _code_hash(code)))
    return code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Manage the local TradeSim installation.")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("profile", nargs="?", help="Existing profile ID to claim")
    action.add_argument("--owner-invite", action="store_true", help="Issue a new single-use owner setup code")
    args = parser.parse_args()
    try:
        if args.owner_invite:
            print(create_owner_invite())
        else:
            print(create_claim(args.profile))
    except ValueError as exc:
        parser.error(str(exc))
