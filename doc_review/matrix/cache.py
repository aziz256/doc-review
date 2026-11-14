"""Content-addressed cell store (SQLite).

A cell's key is hash(engine version, model, document content, column
fingerprint, values of the columns it depends on). So:
  * adding a column computes only that column,
  * adding documents computes only the new rows,
  * re-uploading the same file (any name) is free,
  * editing a column's prompt recomputes only that column (and its dependents).
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from pathlib import Path

from .schema import ENGINE_VERSION, Cell, Column, sha

DEFAULT_PATH = Path(
    os.environ.get("MATRIX_CACHE_PATH", Path.home() / ".cache" / "doc_review" / "matrix.sqlite")
)


def cell_key(model: str, doc_id: str, column: Column, dep_values: dict[str, str]) -> str:
    deps = json.dumps({d: dep_values.get(d, "") for d in sorted(column.depends_on)})
    return sha("|".join([ENGINE_VERSION, model, doc_id, column.fingerprint(), deps]))


class CellCache:
    def __init__(self, path: Path | str = DEFAULT_PATH):
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS cells (key TEXT PRIMARY KEY, cell TEXT NOT NULL, "
            "created_at TEXT DEFAULT CURRENT_TIMESTAMP)"
        )
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS batch_requests (custom_id TEXT PRIMARY KEY, "
            "batch_id TEXT NOT NULL, payload TEXT NOT NULL)"
        )
        self._conn.commit()

    # -- cells -------------------------------------------------------------
    def get_many(self, keys: list[str]) -> dict[str, Cell]:
        out: dict[str, Cell] = {}
        with self._lock:
            for i in range(0, len(keys), 500):
                part = keys[i : i + 500]
                q = f"SELECT key, cell FROM cells WHERE key IN ({','.join('?' * len(part))})"
                for key, raw in self._conn.execute(q, part):
                    out[key] = Cell.from_json(raw)
        return out

    def put(self, key: str, cell: Cell) -> None:
        if cell.status == "error":  # never cache failures; retry next run
            return
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO cells (key, cell) VALUES (?, ?)", (key, cell.to_json())
            )
            self._conn.commit()

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM cells")
            self._conn.commit()

    # -- batch bookkeeping ---------------------------------------------------
    def put_batch_request(self, custom_id: str, batch_id: str, payload: dict) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO batch_requests VALUES (?, ?, ?)",
                (custom_id, batch_id, json.dumps(payload)),
            )
            self._conn.commit()

    def batch_requests(self, batch_id: str) -> dict[str, dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT custom_id, payload FROM batch_requests WHERE batch_id = ?", (batch_id,)
            ).fetchall()
        return {cid: json.loads(p) for cid, p in rows}
