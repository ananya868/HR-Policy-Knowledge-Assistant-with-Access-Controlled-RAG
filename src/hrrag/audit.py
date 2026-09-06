"""Query audit log.

An access-controlled system needs to be able to answer "who saw what, and
when". This records the filter that was applied and the chunk ids that were
returned, not the answer text alone, so a later review can reconstruct exactly
what reached the model for a given user.

Chunk ids rather than chunk text are stored deliberately: the log should not
become a second, unfiltered copy of the corpus.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .filters import describe_filter
from .models import User

SCHEMA = """
CREATE TABLE IF NOT EXISTS query_log (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              TEXT    NOT NULL,
    user_id         TEXT    NOT NULL,
    role            TEXT    NOT NULL,
    region          TEXT    NOT NULL,
    employment_type TEXT    NOT NULL,
    seniority       TEXT    NOT NULL,
    query           TEXT    NOT NULL,
    filter_desc     TEXT    NOT NULL,
    retrieved_ids   TEXT    NOT NULL,
    context_ids     TEXT    NOT NULL,
    n_retrieved     INTEGER NOT NULL,
    n_context       INTEGER NOT NULL,
    answered        INTEGER NOT NULL,
    invalid_citations TEXT  NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_query_log_user ON query_log(user_id);
CREATE INDEX IF NOT EXISTS idx_query_log_ts   ON query_log(ts);
"""


class AuditLog:
    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def record(
        self,
        user: User,
        query: str,
        retrieved_ids: list[str],
        context_ids: list[str],
        answered: bool,
        invalid_citations: list[str] | None = None,
    ) -> int:
        cur = self.conn.execute(
            "INSERT INTO query_log (ts, user_id, role, region, employment_type, seniority,"
            " query, filter_desc, retrieved_ids, context_ids, n_retrieved, n_context,"
            " answered, invalid_citations)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                datetime.now(timezone.utc).isoformat(),
                user.user_id,
                user.role.value,
                user.region.value,
                user.employment_type.value,
                user.seniority.value,
                query,
                describe_filter(user),
                json.dumps(retrieved_ids),
                json.dumps(context_ids),
                len(retrieved_ids),
                len(context_ids),
                int(answered),
                json.dumps(invalid_citations or []),
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def rows(self, limit: int = 50) -> list[dict]:
        cur = self.conn.execute(
            "SELECT * FROM query_log ORDER BY id DESC LIMIT ?", (limit,)
        )
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    def count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM query_log").fetchone()[0])

    def close(self) -> None:
        self.conn.close()
