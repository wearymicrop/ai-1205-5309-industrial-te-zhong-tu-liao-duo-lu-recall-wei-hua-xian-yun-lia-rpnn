"""SQLite WAL connection pool, schema manager, and CAS optimistic lock helpers."""

from __future__ import annotations

import hashlib
import json
import os
import queue
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


class WalConflictError(RuntimeError):
    """Raised when optimistic lock CAS check fails during WAL state mutation."""

    def __init__(self, edition_id: str, expected_version: int, actual_version: int) -> None:
        self.edition_id = edition_id
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"STALE_LOCK_VERSION: edition={edition_id} expected={expected_version} actual={actual_version}"
        )


def canonical_digest(payload: Any) -> str:
    """Compute a deterministic SHA-256 hex digest for JSON-compatible structures."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_policy_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load hazmat recall policy JSON with deterministic fallback defaults."""
    candidate = Path(path) if path else Path(
        os.environ.get("PAINT_POLICY_PATH", Path(__file__).resolve().parents[3] / "configs" / "hazmat_policy.json")
    )
    if candidate.is_file():
        return json.loads(candidate.read_text(encoding="utf-8"))
    return {
        "policy_version": "2026.12.hazmat-v1",
        "bm25": {
            "k1": 1.5,
            "b": 0.75,
            "field_weights": {"resin_family": 2.4, "substrate_tags": 2.1, "spec_code": 2.8, "curing_notes": 1.2},
        },
        "dense": {"dim": 24, "variance_eps": 1e-8},
        "fusion": {
            "rrf_k": 60,
            "lex_weight": 0.45,
            "dense_weight": 0.35,
            "ips_weight": 0.20,
            "quantile_blend": 0.50,
            "ips_propensity_floor": 0.05,
            "logit_temperature": 1.10,
        },
        "hazmat_defaults": {
            "sea_hold_flashpoint_min_c": 23.0,
            "hot_berth_flashpoint_min_c": 28.0,
            "hot_berth_max_voc_g_per_l": 360.0,
            "max_voc_g_per_l": 420.0,
            "un_class_blocked": ["UN1263-PGI"],
        },
        "buyer_metrics": {
            "buyer_id": "BUYER-SHIPYARD-01",
            "limits": {"min_flashpoint_c": 24.0, "max_voc_g_per_l": 430.0},
            "tolerance_ratio": 0.05,
            "scarce_stock_min_liters": 500.0,
        },
    }


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS embargo_editions (
    edition_id TEXT PRIMARY KEY,
    port_code TEXT NOT NULL,
    effective_start TEXT NOT NULL,
    effective_end TEXT NOT NULL,
    status TEXT NOT NULL,
    lock_version INTEGER NOT NULL,
    rules_json TEXT NOT NULL,
    edition_digest TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_embargo_port_status
    ON embargo_editions (port_code, status);

CREATE TABLE IF NOT EXISTS port_intercept_logs (
    intercept_id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL,
    edition_id TEXT NOT NULL,
    batch_id TEXT NOT NULL,
    port_code TEXT NOT NULL,
    reason_code TEXT NOT NULL,
    triggered_rule_id TEXT NOT NULL,
    rule_priority INTEGER NOT NULL,
    detail_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS recall_audit_entries (
    audit_id TEXT PRIMARY KEY,
    query_id TEXT NOT NULL,
    port_code TEXT NOT NULL,
    edition_id TEXT NOT NULL,
    edition_digest TEXT NOT NULL,
    policy_digest TEXT NOT NULL,
    allowed_count INTEGER NOT NULL,
    blocked_count INTEGER NOT NULL,
    total_candidates INTEGER NOT NULL,
    conserved INTEGER NOT NULL,
    metrics_json TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


class HazmatWalPool:
    """Bounded sqlite3 WAL connection pool with explicit write serialization."""

    def __init__(self, db_path: str | Path, pool_size: int = 4) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.pool_size = max(1, int(pool_size))
        self._pool: queue.LifoQueue[sqlite3.Connection] = queue.LifoQueue(maxsize=self.pool_size)
        self._write_lock = threading.RLock()
        self._closed = False
        self._all_conns: list[sqlite3.Connection] = []
        for _ in range(self.pool_size):
            conn = self._open_connection()
            self._all_conns.append(conn)
            self._pool.put(conn)
        with self._write_lock:
            conn = self._pool.get(timeout=5.0)
            try:
                conn.executescript(_SCHEMA_SQL)
            finally:
                self._pool.put(conn)

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=15.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    @contextmanager
    def read_conn(self) -> Iterator[sqlite3.Connection]:
        if self._closed:
            raise RuntimeError("HazmatWalPool is closed")
        conn = self._pool.get(timeout=5.0)
        try:
            yield conn
        finally:
            if not self._closed:
                self._pool.put(conn)

    @contextmanager
    def write_tx(self) -> Iterator[sqlite3.Connection]:
        if self._closed:
            raise RuntimeError("HazmatWalPool is closed")
        with self._write_lock:
            conn = self._pool.get(timeout=5.0)
            try:
                conn.execute("BEGIN IMMEDIATE;")
                yield conn
                conn.execute("COMMIT;")
            except Exception:
                try:
                    conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                raise
            finally:
                if not self._closed:
                    self._pool.put(conn)

    def wal_status(self) -> dict[str, Any]:
        with self.read_conn() as conn:
            mode_row = conn.execute("PRAGMA journal_mode;").fetchone()
            ed_count = conn.execute("SELECT COUNT(*) AS cnt FROM embargo_editions;").fetchone()
            aud_count = conn.execute("SELECT COUNT(*) AS cnt FROM recall_audit_entries;").fetchone()
        return {
            "db_path": str(self.db_path),
            "journal_mode": mode_row[0] if mode_row else "unknown",
            "pool_size": self.pool_size,
            "editions_count": int(ed_count["cnt"]) if ed_count else 0,
            "audit_count": int(aud_count["cnt"]) if aud_count else 0,
        }

    def close(self) -> None:
        with self._write_lock:
            if self._closed:
                return
            self._closed = True
            for conn in self._all_conns[:-1]:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
            if self._all_conns:
                last = self._all_conns[-1]
                try:
                    last.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                except sqlite3.Error:
                    pass
                try:
                    last.close()
                except sqlite3.Error:
                    pass
            self._all_conns.clear()
