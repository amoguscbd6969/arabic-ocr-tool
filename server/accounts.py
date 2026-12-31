"""Persistent account identities and Google OpenID Connect."""
import base64
import hashlib
import os
import secrets
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from threading import Lock

import bcrypt

_SCHEMA_LOCK = Lock()
_INITIALIZED_DATABASES: set[str | Path] = set()


class AccountConflict(Exception):
    pass


class AccountsUnavailable(Exception):
    pass


@contextmanager
def account_db():
    url = os.getenv("STUDIO_ACCOUNT_DATABASE_URL")
    if url:
        import psycopg
        from psycopg.rows import dict_row

        def connect():
            return psycopg.connect(url, connect_timeout=5, row_factory=dict_row)

        database = url
        database_error = psycopg.Error
        placeholder = "%s"
    else:
        if os.getenv("RENDER_EXTERNAL_HOSTNAME") or os.getenv("RENDER") == "true":
            raise AccountsUnavailable
        location = Path(os.getenv("STUDIO_ACCOUNT_DB_PATH", "tmp/accounts/accounts.sqlite3")).resolve()
        database = location
        location.parent.mkdir(mode=0o700, parents=True, exist_ok=True)

        def connect():
            connection = sqlite3.connect(location, timeout=5)
            connection.row_factory = sqlite3.Row
            return connection

        database_error = sqlite3.Error
        placeholder = "?"
    connection = None
    try:
        connection = connect()
        def execute(statement, values=()):
            return connection.execute(statement.replace("?", placeholder), values)

        with _SCHEMA_LOCK:
            if database not in _INITIALIZED_DATABASES:
                execute("""CREATE TABLE IF NOT EXISTS studio_accounts (
                    id TEXT PRIMARY KEY,
                    email TEXT NOT NULL,
                    password_hash TEXT,
                    google_sub TEXT UNIQUE,
                    CHECK (password_hash IS NOT NULL OR google_sub IS NOT NULL)
                )""")
                execute("""CREATE UNIQUE INDEX IF NOT EXISTS studio_password_email
                           ON studio_accounts (email) WHERE password_hash IS NOT NULL""")
                connection.commit()
                _INITIALIZED_DATABASES.add(database)
        with connection:
            yield execute
    except database_error:
        raise AccountsUnavailable from None
    finally:
        if connection is not None:
            connection.close()


def public_account(row):
    return {"id": row["id"], "email": row["email"]}


def create_account(email, *, password_hash=None, google_sub=None):
    with account_db() as execute:
        row = execute(
            """INSERT INTO studio_accounts (id, email, password_hash, google_sub)
               VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING RETURNING id, email""",
            (secrets.token_urlsafe(18), email, password_hash, google_sub),
        ).fetchone()
        if row is None and google_sub:
            row = execute("SELECT id, email FROM studio_accounts WHERE google_sub = ?", (google_sub,)).fetchone()
        if row is None:
            raise AccountConflict
        return public_account(row)


def hash_password(password):
    return bcrypt.hashpw(password, bcrypt.gensalt(rounds=12)).decode("ascii")


# Equalize bcrypt work for unknown email addresses and Google-only accounts.
_DUMMY_HASH = b"$2b$12$mBiUb3Y.Fa.KdaFgl8rhUOEDIBYKOPfByLG5XujkHwnPtVVm1IlYW"


def authenticate(email, password):
    with account_db() as execute:
        row = execute(
            "SELECT id, email, password_hash FROM studio_accounts WHERE email = ? AND password_hash IS NOT NULL",
            (email,),
        ).fetchone()
    stored = row["password_hash"] if row else None
    valid = bcrypt.checkpw(password, stored.encode("ascii") if stored else _DUMMY_HASH)
    return public_account(row) if stored and valid else None


def google_settings():
    client = os.getenv("GOOGLE_CLIENT_ID")
    secret = os.getenv("GOOGLE_CLIENT_SECRET")
    redirect = os.getenv("GOOGLE_REDIRECT_URI")
    return (client, secret, redirect) if client and secret and redirect else None


def pkce_challenge(verifier):
    return base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).rstrip(b"=").decode("ascii")


def google_identity(settings, code, verifier, nonce):
    import requests
    from google.auth.transport.requests import Request
    from google.oauth2.id_token import verify_oauth2_token

    client, secret, redirect = settings
    with requests.post(
        "https://oauth2.googleapis.com/token",
        data={"client_id": client, "client_secret": secret, "redirect_uri": redirect,
              "code": code, "code_verifier": verifier, "grant_type": "authorization_code"},
        timeout=10,
    ) as response:
        response.raise_for_status()
        token = response.json()["id_token"]
    transport = Request()
    claims = verify_oauth2_token(token, lambda *args, **kwargs: transport(*args, **{**kwargs, "timeout": 10}), client)
    if (claims.get("email_verified") is not True or not claims.get("sub") or not claims.get("email")
            or not secrets.compare_digest(str(claims.get("nonce", "")), nonce)):
        raise ValueError("Invalid Google identity")
    return claims["sub"], claims["email"]
