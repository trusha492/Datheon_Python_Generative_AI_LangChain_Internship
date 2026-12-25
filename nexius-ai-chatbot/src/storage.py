
import sqlite3
import json
import uuid
from pathlib import Path
from contextlib import contextmanager


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"

DATA_DIR.mkdir(exist_ok=True)

DB_PATH = DATA_DIR / "chats.sqlite3"


@contextmanager
def get_connection():

    conn = sqlite3.connect(DB_PATH)

    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")

    try:
        with conn:
            yield conn
    finally:
        conn.close()


def initialize_db():

    with get_connection() as conn:

        conn.executescript("""
            CREATE TABLE IF NOT EXISTS chats (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                snapshot TEXT,
                files TEXT NOT NULL DEFAULT '[]'
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id TEXT NOT NULL REFERENCES chats(id),
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                details TEXT NOT NULL DEFAULT '{}'
            );
        """)


def create_chat():

    chat_id = uuid.uuid4().hex

    with get_connection() as conn:

        conn.execute(
            "INSERT INTO chats (id, title) VALUES (?, ?)",
            (chat_id, "New Conversation")
        )

    return chat_id


def get_chats():

    with get_connection() as conn:

        rows = conn.execute(
            "SELECT * FROM chats ORDER BY rowid DESC"
        ).fetchall()

        return [dict(row) for row in rows]


def get_messages(chat_id):

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT role, content, details
            FROM messages
            WHERE chat_id = ?
            ORDER BY id
        """, (chat_id,)).fetchall()

        return [
            {
                **dict(row),
                "details": json.loads(row["details"])
            }
            for row in rows
        ]


def save_turn(chat_id, question, answer, details):

    with get_connection() as conn:

        conn.executemany("""
            INSERT INTO messages
            (chat_id, role, content, details)
            VALUES (?, ?, ?, ?)
        """, [
            (chat_id, "user", question, "{}"),
            (
                chat_id,
                "assistant",
                answer,
                json.dumps(details, ensure_ascii=False)
            )
        ])

        conn.execute("""
            UPDATE chats
            SET title = ?
            WHERE id = ?
            AND title = 'New Conversation'
        """, (question[:50], chat_id))


def clear_history(chat_id):

    with get_connection() as conn:

        conn.execute(
            "DELETE FROM messages WHERE chat_id = ?",
            (chat_id,)
        )

        conn.execute("""
            UPDATE chats
            SET title = 'New Conversation'
            WHERE id = ?
        """, (chat_id,))


def save_snapshot(chat_id, snapshot, filenames):

    with get_connection() as conn:

        conn.execute("""
            UPDATE chats
            SET snapshot = ?, files = ?
            WHERE id = ?
        """, (
            snapshot,
            json.dumps(filenames),
            chat_id
        ))


def get_workspace(chat):

    if not chat["snapshot"]:
        return DATA_DIR

    return (
        DATA_DIR / "workspaces"
        / chat["id"] / chat["snapshot"] / "files"
    )

import sqlite3
import json
import uuid
from pathlib import Path
from contextlib import contextmanager


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"

DATA_DIR.mkdir(exist_ok=True)

DB_PATH = DATA_DIR / "chats.sqlite3"


@contextmanager
def get_connection():

    conn = sqlite3.connect(DB_PATH)

    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")

    try:
        with conn:
            yield conn
    finally:
        conn.close()


def initialize_db():

    with get_connection() as conn:

        conn.executescript("""
            CREATE TABLE IF NOT EXISTS chats (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                snapshot TEXT,
                files TEXT NOT NULL DEFAULT '[]'
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id TEXT NOT NULL REFERENCES chats(id),
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                details TEXT NOT NULL DEFAULT '{}'
            );
        """)


def create_chat():

    chat_id = uuid.uuid4().hex

    with get_connection() as conn:

        conn.execute(
            "INSERT INTO chats (id, title) VALUES (?, ?)",
            (chat_id, "New Conversation")
        )

    return chat_id


def get_chats():

    with get_connection() as conn:

        rows = conn.execute(
            "SELECT * FROM chats ORDER BY rowid DESC"
        ).fetchall()

        return [dict(row) for row in rows]


def get_messages(chat_id):

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT role, content, details
            FROM messages
            WHERE chat_id = ?
            ORDER BY id
        """, (chat_id,)).fetchall()

        return [
            {
                **dict(row),
                "details": json.loads(row["details"])
            }
            for row in rows
        ]


def save_turn(chat_id, question, answer, details):

    with get_connection() as conn:

        conn.executemany("""
            INSERT INTO messages
            (chat_id, role, content, details)
            VALUES (?, ?, ?, ?)
        """, [
            (chat_id, "user", question, "{}"),
            (
                chat_id,
                "assistant",
                answer,
                json.dumps(details, ensure_ascii=False)
            )
        ])

        conn.execute("""
            UPDATE chats
            SET title = ?
            WHERE id = ?
            AND title = 'New Conversation'
        """, (question[:50], chat_id))


def clear_history(chat_id):

    with get_connection() as conn:

        conn.execute(
            "DELETE FROM messages WHERE chat_id = ?",
            (chat_id,)
        )

        conn.execute("""
            UPDATE chats
            SET title = 'New Conversation'
            WHERE id = ?
        """, (chat_id,))


def save_snapshot(chat_id, snapshot, filenames):

    with get_connection() as conn:

        conn.execute("""
            UPDATE chats
            SET snapshot = ?, files = ?
            WHERE id = ?
        """, (
            snapshot,
            json.dumps(filenames),
            chat_id
        ))


def get_workspace(chat):

    if not chat["snapshot"]:
        return DATA_DIR

    return (
        DATA_DIR / "workspaces"
        / chat["id"] / chat["snapshot"] / "files"
    )